import json
from argparse import ArgumentError
from dataclasses import dataclass
from datetime import datetime, timedelta
from inspect import signature

import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from jsonargparse import ArgumentParser
from pydantic import ValidationError

import geosave as gs
from geosave.ml import (
    AutoPipeline,
    BasePipeline,
    Composite,
    MaskAndScale,
    PipelineInput,
    PipelineOutput,
    RasterStep,
    SCLCloudMask,
    SelectBand,
    SelectBands,
    preprocess_rasters,
)
from tests.geodata.conftest import _refuse
from tests.geodata.raster.scene import build_scene


def test_a_saved_recipe_decodes_then_composites_only_its_targets_lazily():
    parser = ArgumentParser(exit_on_error=False)
    parser.add_argument("--preprocessing", type=list[RasterStep])
    config = parser.parse_object(
        {
            "preprocessing": [
                {
                    "class_path": "geosave.ml.MaskAndScale",
                    "init_args": {"targets": ["s2"]},
                },
                {
                    "class_path": "geosave.ml.Composite",
                    "init_args": {
                        "targets": ["s2"],
                        "freq": "10D",
                        "method": "median",
                        "closed": "right",
                        "label": "right",
                        "offset": "1D",
                    },
                },
            ]
        }
    )
    saved = yaml.safe_load(parser.dump(config))
    recipe = parser.instantiate_classes(parser.parse_object(saved)).preprocessing
    assert recipe[-1].origin == "start_day"

    dates = pd.to_datetime(["2024-07-08", "2024-07-09", "2024-07-12"])
    reflectance = (build_scene(times=dates) * 10).astype("uint16")
    for band in reflectance.data_vars.values():
        band.attrs.update(scale_factor=np.float32(0.1), _FillValue=np.uint16(0))

    radar = build_scene()
    data = {"s2": reflectance, "s1": radar}

    with dask.config.set(scheduler=_refuse):
        prepared = preprocess_rasters(data, recipe)

    assert prepared["s1"] is radar

    composite = prepared["s2"]
    assert composite.red.dtype == "float32"
    assert composite.time.dt.day.values.tolist() == [9, 19]

    # The first pixel on July 8 is fill. Only July 9 contributes to its median.
    np.testing.assert_allclose(composite.red[:, 0, :2], [[100, 51], [200, 201]])


def test_a_config_refuses_an_unknown_reducer_before_building():
    parser = ArgumentParser(exit_on_error=False)
    parser.add_argument("--composite", type=Composite)

    with pytest.raises(ArgumentError, match="medain"):
        parser.parse_object(
            {
                "composite": {
                    "class_path": "geosave.ml.Composite",
                    "init_args": {
                        "freq": "MS",
                        "method": "medain",
                        "targets": ["s2"],
                    },
                }
            }
        )


@dataclass
class LocalProduct:
    path: str

    def load(self, region):
        return gs.open_raster(self.path).gs.crop(region.extent)


def test_training_config_accepts_products_with_optional_load_arguments():
    parser = ArgumentParser(exit_on_error=False)
    parser.add_argument("--products", type=dict[str, gs.products.RasterProduct])
    settings = parser.parse_object(
        {
            "products": {
                "image": {
                    "class_path": "geosave.products.Sentinel2L2A",
                    "init_args": {"bands": ["B04"], "provider": "element84"},
                }
            }
        }
    )
    saved = yaml.safe_load(parser.dump(settings))
    assert saved["products"]["image"]["class_path"] == "geosave.products.Sentinel2L2A"
    product = parser.instantiate_classes(parser.parse_object(saved)).products["image"]
    assert product == gs.products.Sentinel2L2A(bands=["B04"], provider="element84")


def test_a_release_keeps_the_product_masks_and_calendar(tmp_path):
    from geosave.ml.torch import Module, SegmentationPipeline

    model = Module.from_config(
        {
            "modules": {
                "head": {
                    "class_path": "geosave.ml.torch.models.modules.DenseHead",
                    "init_args": {"feature_channels": 4, "out_channels": 2},
                }
            },
        }
    )
    products = {
        "optical": gs.products.Sentinel2L2A(bands=["B04", "SCL"], provider="element84"),
        "dem": LocalProduct("dem.tif"),
    }
    preprocessing = [
        SelectBands(bands=["B04"], targets=["optical"], output="feature_map"),
        SelectBand(source="optical", band="SCL", output="classification"),
        SCLCloudMask(source="classification", output="s2_clouds"),
        MaskAndScale(targets=["feature_map"]),
        Composite(
            freq="10D",
            method="mean",
            targets=["feature_map"],
            mask_sources={"s2_clouds": "feature_map"},
            exclude=["s2_clouds"],
            origin=datetime(2025, 1, 1),
            offset=timedelta(days=1),
        ),
    ]
    pipeline = SegmentationPipeline(
        model,
        class_map={0: "water", 1: "land"},
        chip_size=32,
        nodata=255,
        products=products,
        preprocessing=preprocessing,
    )
    recipe = json.dumps(pipeline.to_config())
    config = json.loads(recipe)
    rebuilt = SegmentationPipeline.from_config(config)
    assert config == json.loads(recipe)
    assert rebuilt.model is not model
    assert rebuilt.model.config == model.config
    assert rebuilt.class_map == pipeline.class_map
    invalid = config["init_args"] | {
        "preprocessing": [config["init_args"]["products"]["dem"]]
    }
    with pytest.raises(ArgumentError, match="preprocessing"):
        SegmentationPipeline.from_config(config | {"init_args": invalid})

    pipeline.save_pretrained(tmp_path)
    loaded = AutoPipeline.from_pretrained(
        tmp_path, local_files_only=True, chip_overlap=0.25
    )
    assert isinstance(loaded, SegmentationPipeline)
    assert loaded.chip_overlap == 0.25
    assert loaded.products["dem"] == LocalProduct("dem.tif")
    optical = loaded.products["optical"]
    assert isinstance(optical, gs.products.Sentinel2L2A)
    assert optical.provider == "element84"

    scene = build_scene(times=pd.to_datetime(["2025-01-02", "2025-01-07"])).rename(
        red="B04"
    )
    rasters = {
        "optical": scene.assign(SCL=xr.where(scene.B04 >= 100, 9, 4)),
        "dem": build_scene(times=None).rename(red="elevation"),
    }
    before = pipeline.preprocess(rasters)
    after = loaded.preprocess(rasters)
    assert not after["s2_clouds"].any().compute().item()
    assert after["optical"] is rasters["optical"]
    assert after["feature_map"].gs.spatial_vars == ("B04",)
    np.testing.assert_allclose(after["feature_map"].B04[0], scene.B04[0])
    xr.testing.assert_identical(before["feature_map"], after["feature_map"])


class PromptInput(PipelineInput):
    prompt: str
    suffix: str = "?"


class PromptOutput(PipelineOutput):
    label: str


class PromptPipeline(BasePipeline[PromptInput, PromptOutput]):
    input_type = PromptInput
    output_type = PromptOutput

    def __init__(self, prefix: str):
        self._prefix = prefix

    def __call__(
        self, *, prompt: str, suffix: str = "?", uppercase: bool = False
    ) -> PromptOutput:
        data = PromptInput(prompt=prompt, suffix=suffix)
        label = self._prefix + data.prompt + data.suffix
        return PromptOutput(label=label.upper() if uppercase else label)


def test_custom_pipeline_call_and_release(tmp_path):
    pipeline = PromptPipeline("Find ")
    data = PromptInput(prompt="trees")
    pipeline.save_pretrained(tmp_path)
    restored = AutoPipeline.from_pretrained(tmp_path, local_files_only=True)

    assert restored.input_type is PromptInput
    assert restored.output_type is PromptOutput
    assert list(signature(restored).parameters) == [
        "prompt",
        "suffix",
        "uppercase",
    ]
    assert restored(prompt="trees") == PromptOutput(label="Find trees?")
    assert restored(prompt="trees", suffix="!", uppercase=True).label == "FIND TREES!"
    with pytest.raises(ValidationError, match="prompt"):
        restored(prompt=None)
    with pytest.raises(TypeError, match="prompt"):
        restored()
    with pytest.raises(TypeError):
        restored(data)


def test_saving_warns_about_nested_notebook_steps(tmp_path):
    from geosave.ml.torch import ModelBuilder, SegmentationPipeline
    from geosave.ml.torch.models.modules import DenseHead

    class NotebookStep(SelectBands):
        __module__ = "__main__"
        __qualname__ = "NotebookStep"

    pipeline = SegmentationPipeline(
        ModelBuilder()
        .add("head", DenseHead(out_channels=2, feature_channels=1))
        .build(),
        class_map={0: "water", 1: "land"},
        chip_size=32,
        nodata=255,
        preprocessing=[NotebookStep(bands=["red"])],
    )
    with pytest.warns(UserWarning, match=r"__main__\.NotebookStep.*config\.json"):
        pipeline.save_pretrained(tmp_path)


class PromptSequence(BasePipeline[PromptInput, PromptOutput]):
    input_type = PromptInput
    output_type = PromptOutput

    def __init__(self, steps: list[PromptPipeline]):
        self.steps = steps

    def __call__(self, *, prompt: str, suffix: str = "?") -> PromptOutput:
        data = PromptInput(prompt=prompt, suffix=suffix)
        label = data.prompt
        for step in self.steps:
            label = step(prompt=label, suffix=data.suffix).label
        return PromptOutput(label=label)


def test_auto_pipeline_restores_a_composed_workflow(tmp_path):
    workflow = PromptSequence([PromptPipeline("Find "), PromptPipeline("Check ")])
    rebuilt = AutoPipeline.from_config(json.loads(json.dumps(workflow.to_config())))
    assert rebuilt(prompt="trees").label == "Check Find trees??"

    workflow.save_pretrained(tmp_path)
    assert {entry.name for entry in tmp_path.iterdir()} == {"config.json", "README.md"}
    loaded = AutoPipeline.from_pretrained(tmp_path, local_files_only=True)
    assert isinstance(loaded, PromptSequence)
    assert loaded(prompt="trees").label == "Check Find trees??"
