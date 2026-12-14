from argparse import ArgumentError
from dataclasses import dataclass
from datetime import datetime, timedelta

import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from jsonargparse import ArgumentParser

import geosave as gs
from geosave.ml import (
    Composite,
    Ingestor,
    MaskAndScale,
    Pipeline,
    PipelineData,
    Preprocessor,
    SCLCloudMask,
    SelectBands,
)
from tests.geodata.conftest import _refuse
from tests.geodata.raster.sampling.conftest import build_scene


def test_a_saved_recipe_decodes_then_composites_only_its_targets_lazily():
    parser = ArgumentParser(exit_on_error=False)
    parser.add_argument("--preprocessor", type=Preprocessor)
    config = parser.parse_object(
        {
            "preprocessor": {
                "steps": [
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
        }
    )
    saved = yaml.safe_load(parser.dump(config))
    recipe = parser.instantiate_classes(parser.parse_object(saved)).preprocessor
    assert recipe.steps[-1].origin == "start_day"

    dates = pd.to_datetime(["2024-07-08", "2024-07-09", "2024-07-12"])
    reflectance = (build_scene(times=dates) * 10).astype("uint16")
    for band in reflectance.data_vars.values():
        band.attrs.update(scale_factor=np.float32(0.1), _FillValue=np.uint16(0))

    radar = build_scene()
    data = PipelineData(
        {"s2": reflectance, "s1": radar}, metadata={"region": radar.gs.region}
    )

    with dask.config.set(scheduler=_refuse):
        prepared = recipe(data)

    assert prepared.metadata == data.metadata
    assert prepared.rasters["s1"] is radar

    composite = prepared.rasters["s2"]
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
class LocalProduct(gs.products.RasterProduct):
    path: str

    def load(self, region, *, geobox=None):
        return gs.open_raster(self.path)[self.bands].gs.crop(region.extent)


def test_a_release_keeps_the_product_masks_and_calendar(tmp_path):
    from geosave.ml.torch import ModelChain, SegmentationPredictor

    model = ModelChain.from_config(
        {
            "head": {
                "name": "segmentation",
                "init_args": {"feature_channels": 4, "num_classes": 2},
            }
        }
    )
    predictor = SegmentationPredictor(
        {0: "water", 1: "land"}, gs.Chipping(32), nodata=255, invalid_mask="s2_clouds"
    )
    ingestor = Ingestor(
        {
            "optical": gs.products.Sentinel2L2A(
                bands=["B04", "SCL"], provider=gs.products.Sentinel2Provider.element84
            ),
            "dem": LocalProduct("dem.tif", bands=["elevation"]),
        }
    )
    preprocessor = Preprocessor(
        [
            SelectBands(["B04"], targets=["optical"], output="image"),
            SCLCloudMask(source="optical", output="s2_clouds"),
            MaskAndScale(targets=["image"]),
            Composite(
                "10D",
                "mean",
                targets=["image"],
                mask_sources={"s2_clouds": "image"},
                exclude=["s2_clouds"],
                origin=datetime(2025, 1, 1),
                offset=timedelta(days=1),
            ),
        ]
    )
    pipeline = Pipeline(model, predictor, ingestor=ingestor, preprocessor=preprocessor)
    pipeline.save_pretrained(tmp_path)
    loaded = Pipeline.from_pretrained(tmp_path, local_files_only=True)
    assert loaded.ingestor is not None
    assert loaded.ingestor.products["dem"] == LocalProduct(
        "dem.tif", bands=["elevation"]
    )
    optical = loaded.ingestor.products["optical"]
    assert isinstance(optical, gs.products.Sentinel2L2A)
    assert optical.provider == gs.products.Sentinel2Provider.element84
    assert isinstance(loaded.predictor, SegmentationPredictor)
    assert loaded.predictor.invalid_mask == "s2_clouds"

    scene = build_scene(times=pd.to_datetime(["2025-01-02", "2025-01-07"])).rename(
        red="B04"
    )
    data = PipelineData(
        {
            "optical": scene.assign(SCL=xr.where(scene.B04 >= 100, 9, 4)),
            "dem": build_scene(times=None).rename(red="elevation"),
        }
    )
    before = preprocessor(ingestor(data)).rasters
    after = loaded.preprocessor(loaded.ingestor(data)).rasters
    assert not after["s2_clouds"].any().compute().item()
    assert after["optical"] is data.rasters["optical"]
    assert list(after["image"].data_vars) == ["B04"]
    np.testing.assert_allclose(after["image"].B04[0], scene.B04[0])
    for name in before:
        xr.testing.assert_identical(before[name], after[name])
