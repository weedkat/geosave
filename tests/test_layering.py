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
        from geosave.ml import Ingestor, PipelineData
        from tests.geodata.raster.sampling.conftest import build_scene

        class Product(gs.products.RasterProduct):
            def load(self, region, *, geobox=None):
                return build_scene()[self.bands]

        ingestor = Ingestor({"image": Product(bands=["red"])})
        result = ingestor(PipelineData(metadata={"region": build_scene().gs.region}))
        assert list(result.rasters["image"].data_vars) == ["red"]
        loaded = {"pystac", "odc.stac", "planetary_computer"}.intersection(sys.modules)
        assert not loaded, loaded
    """)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_only_framework_predictors_import_their_framework():
    pipeline = ML / "pipeline"
    frameworks = {
        "torch",
        "lightning",
        "pytorch_lightning",
        "tensorflow",
        "keras",
        "jax",
    }

    for path in pipeline.rglob("*.py"):
        for name in imported_names(path):
            module = name.removeprefix("geosave.ml.").removeprefix(
                "pipeline.prediction."
            )
            framework = module.partition(".")[0]

            if framework in frameworks:
                assert path.is_relative_to(pipeline / "prediction" / framework), (
                    path,
                    name,
                )


def test_the_model_imports_no_training_code():
    for path in (ML / "torch" / "model").rglob("*.py"):
        for name in imported_names(path):
            assert name.partition(".")[0] not in {"lightning", "pytorch_lightning"}, (
                path,
                name,
            )

            if name.startswith("geosave.ml."):
                module = name.removeprefix("geosave.ml.torch.").partition(".")[0]
                assert module in {"model", "typing"}, (path, name)


@pytest.mark.slow
def test_discovering_and_building_a_model_loads_no_lightning():
    code = dedent("""
        import sys
        import geosave.cli.main
        import geosave.ml.torch as models

        assert set(models.__all__) <= set(dir(models))

        models.ModelChain.from_config({
            "head": {
                "name": "segmentation",
                "init_args": {"feature_channels": 4, "num_classes": 2},
            },
        })

        loaded = {"lightning", "pytorch_lightning"}.intersection(sys.modules)
        assert not loaded, loaded
    """)

    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
