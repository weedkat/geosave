"""Every example notebook runs from top to bottom."""

from __future__ import annotations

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
    name: str, workdir: Path, data: Path | None = None, *, through: str | None = None
) -> list[nbformat.NotebookNode]:
    """Execute a notebook or its opening section in a fresh kernel.

    Args:
        name: Notebook file in `examples/`.
        workdir: Directory containing the lesson's inputs and any project modules.
        data: Folder linked as `data/` for inputs and outputs shared across lessons.
        through: Last cell ID to run when checking only the opening section.

    Returns:
        The notebook's executed code cells and outputs.
    """
    if data is not None:
        (workdir / "data").symlink_to(data, target_is_directory=True)
    if name in {"00_quickstart.ipynb", "02_sources.ipynb", "04_pipeline.ipynb"}:
        shutil.copy(EXAMPLES / "khdtk.geojson", workdir)
    notebook = nbformat.read(EXAMPLES / name, as_version=4)
    if through is not None:
        ids = [cell.id for cell in notebook.cells]
        notebook.cells = notebook.cells[: ids.index(through) + 1]

    client = NotebookClient(
        notebook,
        timeout=1200,
        kernel_name="python3",
        resources={"metadata": {"path": workdir}},
    )
    client.execute()
    return [cell for cell in notebook.cells if cell.cell_type == "code"]


def _scalars(run: Path) -> dict[str, int]:
    """Count the points logged per TensorBoard scalar of one named run."""
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    events = EventAccumulator(str(run))
    events.Reload()
    counts = {}
    for tag in events.Tags()["scalars"]:
        points = events.Scalars(tag)
        if "loss" in tag:
            assert all(math.isfinite(point.value) for point in points), tag
        counts[tag] = len(points)
    return counts


@pytest.mark.slow
@pytest.mark.integration
def test_raster_map_runs(tmp_path: Path) -> None:
    """Map the Davis crop with the live Sentinel-2 L2A product."""
    import geosave as gs

    code = _run("01_rasters.ipynb", tmp_path, through="write")
    assert all(cell.execution_count is not None for cell in code)

    with gs.open_raster(tmp_path / "output/ndvi.tif") as saved:
        assert saved.ndvi.shape == (337, 267)
        assert saved.ndvi.mean().compute().item() == pytest.approx(0.40, abs=0.01)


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
    import geosave as gs

    workdir, code = quickstart_lesson

    assert all(cell.execution_count is not None for cell in code)
    scalars = _scalars(workdir / "lightning_logs/00_quickstart/version_0")
    assert scalars["val_iou_macro"] == 2
    assert "test_iou_macro" in scalars

    release = data / "landcover_pipeline"
    assert (release / "config.json").is_file()
    assert (release / "model/config.json").is_file()
    assert (release / "model/model.safetensors").is_file()

    maps = gs.open_vector(data / "khdtk_maps/2023/catalog.parquet")
    with gs.open_raster(maps.iloc[0].stac.to_item().assets["class_id"].href) as product:
        assert len(product.class_id.gs.flags.class_map) == 9
        assert product.class_id.gs.nodata == 255


@pytest.mark.slow
@pytest.mark.integration
def test_rasters_runs(tmp_path: Path, data: Path) -> None:
    code = _run("01_rasters.ipynb", tmp_path, data)

    assert all(cell.execution_count is not None for cell in code)


@pytest.mark.slow
@pytest.mark.integration
def test_sources_runs(tmp_path: Path) -> None:
    import numpy as np

    import geosave as gs

    code = _run("02_sources.ipynb", tmp_path)

    assert all(cell.execution_count is not None for cell in code)
    with gs.open_raster(tmp_path / "data/jakarta/ndvi.tif") as saved:
        assert list(saved.data_vars) == ["NDVI"]
        assert saved.gs.crs == "EPSG:32748"
        assert str(saved.time.values).startswith("2019-08-")
        assert np.nanstd(saved.NDVI.values) > 0

        with gs.open_raster(tmp_path / "data/jakarta/monthly.zarr") as monthly:
            assert monthly.gs.geobox == saved.gs.geobox
            assert monthly.sizes["time"] == 1
            assert {"B02", "B03", "B04", "B08", "VV", "VH", "NDVI"} == set(
                monthly.data_vars
            )
            np.testing.assert_allclose(monthly.NDVI.values[0], saved.NDVI.values)
            assert np.isfinite(monthly.VV.values).any()


@pytest.mark.slow
@pytest.mark.integration
def test_model_runs(tmp_path: Path, data: Path) -> None:
    code = _run("03_model.ipynb", tmp_path, data)

    assert all(cell.execution_count is not None for cell in code)
    scalars = _scalars(tmp_path / "lightning_logs/03_model/version_0")
    for tag in ("train_iou_macro", "val_loss", "val_iou_macro", "val_accuracy_micro"):
        assert scalars[tag] == 2


@pytest.mark.slow
@pytest.mark.integration
def test_pipeline_runs(quickstart_lesson, tmp_path: Path, data: Path) -> None:
    """Follow the custom publisher's links to the classified maps."""
    import geosave as gs

    code = _run("04_pipeline.ipynb", tmp_path, data)
    assert all(cell.execution_count is not None for cell in code)

    forest = gs.open_vector(data / "khdtk_forest/2019/catalog.parquet")
    first = forest.iloc[0].stac.to_item()
    assert set(first.assets) == {"forest", "forest_probability"}

    with gs.open_raster(first.assets["forest"].href) as product:
        assert product.forest.gs.flags.class_map == {0: "other", 1: "forest"}
