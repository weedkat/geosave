"""Shared pipeline stages and released models have independent dependencies."""

import ast
import subprocess
import sys
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path
from textwrap import dedent

import pytest

SRC = Path(__file__).parents[1] / "src"
ML = SRC / "geosave" / "ml"


def imported_names(path: Path) -> Iterator[str]:
    """Resolve both import styles, including imports inside functions."""
    package = ".".join(path.parent.relative_to(SRC).parts)

    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name

        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)

            for alias in node.names:
                yield f"{module}.{alias.name}"


def test_an_sdk_product_can_run_ingestion_without_importing_stac():
    code = dedent("""
        import sys
        import geosave as gs
        from geosave.ml.torch import SegmentationPipeline, ModelBuilder
        from geosave.ml.torch.models.modules import DenseHead
        from tests.geodata.raster.scene import build_scene

        class Product:
            def load(self, region):
                return build_scene()[["red"]]

        pipeline = SegmentationPipeline(
            ModelBuilder().add("head", DenseHead(out_channels=2, feature_channels=1)).build(),
            products={"image": Product()},
            class_map={0: "water", 1: "land"}, nodata=255, chip_size=4,
        )
        data = pipeline.input_type(region=build_scene().gs.region)
        result = pipeline.ingest(data=data)
        assert list(result["image"].data_vars) == ["red"]
        loaded = {"pystac", "odc.stac", "planetary_computer"}.intersection(sys.modules)
        assert not loaded, loaded
    """)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_pipeline_is_framework_independent():
    frameworks = {
        "torch",
        "lightning",
        "pytorch_lightning",
        "tensorflow",
        "keras",
        "jax",
    }

    for path in (ML / "pipeline").rglob("*.py"):
        for name in imported_names(path):
            module = name.removeprefix("geosave.ml.")
            assert module.partition(".")[0] not in frameworks, (path, name)


def test_torch_pipelines_do_not_depend_on_training():
    for path in (ML / "torch" / "pipelines").rglob("*.py"):
        for name in imported_names(path):
            assert name.partition(".")[0] not in {"lightning", "pytorch_lightning"}, (
                path,
                name,
            )
            assert not f"{name}.".startswith("geosave.ml.torch.tasks."), (path, name)


def test_the_model_imports_no_training_code():
    for path in (ML / "torch" / "models").rglob("*.py"):
        for name in imported_names(path):
            assert name.partition(".")[0] not in {"lightning", "pytorch_lightning"}, (
                path,
                name,
            )

            if name.startswith("geosave.ml."):
                module = name.removeprefix("geosave.ml.torch.").partition(".")[0]
                assert module == "models", (path, name)


@pytest.mark.slow
def test_discovering_and_building_a_model_loads_no_lightning():
    code = dedent("""
        import sys
        import geosave.cli.main
        import geosave.ml.torch as models

        assert set(models.__all__) <= set(dir(models))

        import geosave as gs

        gs.create_torch_model("segmentation")

        loaded = {"lightning", "pytorch_lightning"}.intersection(sys.modules)
        assert not loaded, loaded
    """)

    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
