"""Every example notebook runs from top to bottom."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

EXAMPLES = Path(__file__).parents[2] / "examples"


@pytest.fixture(scope="session")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Share the notebooks' teaching-data download and model release."""
    return tmp_path_factory.mktemp("data")


def _run(
    name: str, workdir: Path, data: Path | None = None
) -> list[nbformat.NotebookNode]:
    """Execute a notebook in a fresh kernel.

    Args:
        name: Notebook file in `examples/`.
        workdir: Directory containing the lesson's inputs and any project modules.
        data: Folder linked as `data/` for inputs and outputs shared across lessons.

    Returns:
        The notebook's executed code cells and outputs.
    """
    if data is not None:
        (workdir / "data").symlink_to(data, target_is_directory=True)
    if name in {"00_quickstart.ipynb", "04_pipeline.ipynb"}:
        shutil.copy(EXAMPLES / "khdtk.geojson", workdir)
    notebook = nbformat.read(EXAMPLES / name, as_version=4)

    client = NotebookClient(
        notebook,
        timeout=1200,
        kernel_name="python3",
        resources={"metadata": {"path": workdir}},
    )
    client.execute()
    return [cell for cell in notebook.cells if cell.cell_type == "code"]


@pytest.fixture(scope="session")
def quickstart_lesson(
    tmp_path_factory: pytest.TempPathFactory, data: Path
) -> tuple[Path, list[nbformat.NotebookNode]]:
    """Release the model used by the pipeline lesson and map the 2023 imagery."""
    workdir = tmp_path_factory.mktemp("quickstart_lesson")
    code = _run("00_quickstart.ipynb", workdir, data)
    return workdir, code


@pytest.mark.slow
@pytest.mark.integration
def test_quickstart_runs(quickstart_lesson, data: Path) -> None:
    """Train with the segmentation task and release the run as a pipeline."""
    import pandas as pd
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    import geosave as gs

    workdir, code = quickstart_lesson

    for cell in code:
        if "skip-execution" not in cell.metadata.get("tags", []):
            assert cell.execution_count is not None

    run = workdir / "lightning_logs/00_quickstart/0"
    assert (run / "checkpoints/last.ckpt").is_file()
    events = EventAccumulator(str(run)).Reload()
    assert len(events.Scalars("train_loss_epoch")) == 2
    assert events.Scalars("train_loss_step")

    metrics = pd.read_csv(run / "csv/0/metrics.csv")
    for column in ["train_loss_step", "train_loss_epoch", "val_loss"]:
        values = metrics[column].dropna()
        assert len(values) and all(math.isfinite(value) for value in values)

    assert metrics["train_loss_epoch"].count() == 2
    for column in ["train_accuracy_micro", "val_accuracy_micro", "val_iou_macro"]:
        assert metrics.loc[metrics[column].notna(), "epoch"].tolist() == [0, 1]
    assert metrics["test_iou_macro"].count() == 1

    release = data / "landcover_pipeline"
    assert (release / "config.json").is_file()
    assert (release / "model.safetensors").is_file()

    maps = gs.open_vector(data / "khdtk_maps/2023/catalog.parquet")
    with gs.open_raster(maps.iloc[0].stac.to_item().assets["class_id"].href) as product:
        assert len(product.class_id.gs.flags.class_map) == 9
        assert product.class_id.gs.nodata == 255


@pytest.mark.slow
@pytest.mark.integration
def test_rasters_runs(tmp_path: Path) -> None:
    """Map the quickstart tile and verify the saved NDVI values."""
    import geosave as gs

    code = _run("01_rasters.ipynb", tmp_path)
    assert all(cell.execution_count is not None for cell in code)

    with gs.open_raster(tmp_path / "output/ndvi.tif") as saved:
        assert saved.ndvi_mean.shape == (510, 510)
        assert saved.ndvi_mean.max().compute().item() == pytest.approx(
            0.39170, abs=1e-5
        )


@pytest.mark.slow
@pytest.mark.integration
def test_sources_runs(tmp_path: Path) -> None:
    import numpy as np

    import geosave as gs

    code = _run("02_sources.ipynb", tmp_path)

    assert all(cell.execution_count is not None for cell in code)
    with gs.open_raster(tmp_path / "data/jakarta/monthly.zarr") as monthly:
        assert monthly.gs.crs == "EPSG:32748"
        assert monthly.sizes["time"] == 1
        assert str(monthly.time.values[0]).startswith("2019-08-01")
        assert set(monthly.data_vars) == {"B02", "B03", "B04", "VV", "VH"}
        for band in monthly.data_vars:
            assert monthly[band].gs.geobox == monthly.gs.geobox
            assert np.nanstd(monthly[band].values) > 0


@pytest.mark.slow
def test_model_runs(tmp_path: Path) -> None:
    code = _run("03_model.ipynb", tmp_path)

    assert all(cell.execution_count is not None for cell in code)
    release = tmp_path / "model/custom_segmentation"
    config = json.loads((release / "config.json").read_text())
    modules = config["modules"]
    assert modules["encoder"]["class_path"].endswith(".TinyEncoder")
    assert modules["decoder"]["class_path"].endswith(".TinyDecoder")
    assert modules["head"]["class_path"].endswith(".DenseHead")
    assert (release / "model.safetensors").is_file()


@pytest.mark.slow
@pytest.mark.integration
def test_pipeline_runs(quickstart_lesson, tmp_path: Path, data: Path) -> None:
    """Extend the quickstart release and use the reloaded workflow on a region."""
    code = _run("04_pipeline.ipynb", tmp_path, data)

    assert all(cell.execution_count is not None for cell in code)
    assert code[-1].outputs
    assert (tmp_path / "model/forest_pipeline/config.json").is_file()


@pytest.mark.slow
def test_training_runs(tmp_path: Path) -> None:
    """Reload the synthetic RGB pipeline outside the notebook kernel."""
    from geosave.ml import AutoPipeline
    from geosave.ml.torch import SegmentationPipeline

    code = _run("05_training.ipynb", tmp_path)
    assert all(cell.execution_count is not None for cell in code)

    release = tmp_path / "model/color_segmentation"
    pipeline = AutoPipeline.from_pretrained(release, local_files_only=True)
    assert isinstance(pipeline, SegmentationPipeline)
    assert pipeline.class_map == {0: "red", 1: "green", 2: "blue"}
