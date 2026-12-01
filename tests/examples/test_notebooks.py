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
    """Execute one notebook in a fresh kernel.

    Args:
        name: Notebook file in `examples/`.
        workdir: Directory containing the lesson's inputs and any project modules.
        data: Folder linked as `data/` for inputs and outputs shared across lessons.

    Returns:
        The notebook's executed code cells and outputs.
    """
    if data is not None:
        (workdir / "data").symlink_to(data, target_is_directory=True)
    if name in {"02_sources.ipynb", "04_pipeline.ipynb"}:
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
def test_basics_runs(tmp_path: Path, data: Path) -> None:
    code = _run("00_basics.ipynb", tmp_path, data)

    assert all(cell.execution_count is not None for cell in code)
    scalars = _scalars(tmp_path / "lightning_logs/00_basics/version_0")
    for tag in ("train_loss_step", "val_loss", "val_miou", "val_accuracy"):
        assert tag in scalars
    # One validation point per epoch: a single epoch would plot as a dot.
    assert scalars["val_miou"] > 1


@pytest.mark.slow
@pytest.mark.integration
def test_model_runs(tmp_path: Path, data: Path) -> None:
    code = _run("01_model.ipynb", tmp_path, data)

    assert all(cell.execution_count is not None for cell in code)
    assert "val_miou" in _scalars(tmp_path / "lightning_logs/01_model/version_0")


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


@pytest.fixture(scope="session")
def inputs_lesson(
    tmp_path_factory: pytest.TempPathFactory, data: Path
) -> tuple[Path, list[nbformat.NotebookNode]]:
    """Run lesson 3 once to produce the release for lesson 4."""
    workdir = tmp_path_factory.mktemp("landcover_lessons")
    code = _run("03_inputs.ipynb", workdir, data)
    return workdir, code


@pytest.mark.slow
@pytest.mark.integration
def test_inputs_runs(inputs_lesson, data: Path) -> None:
    workdir, code = inputs_lesson
    assert all(cell.execution_count is not None for cell in code)
    assert "val_miou" in _scalars(workdir / "lightning_logs/03_inputs/version_0")
    release = data / "landcover_release"
    config = json.loads((release / "config.json").read_text())
    assert list(config) == ["encoder", "decoder", "head"]
    assert config["encoder"]["init_args"]["pretrained"] is False
    assert (release / "model.safetensors").is_file()
    assert (release / "labels.yaml").is_file()


@pytest.mark.slow
@pytest.mark.integration
def test_pipeline_runs(inputs_lesson, tmp_path: Path, data: Path) -> None:
    """Run the released network through hand-written and built-in stages, then publish maps."""
    import geosave as gs

    code = _run("04_pipeline.ipynb", tmp_path, data)
    assert all(cell.execution_count is not None for cell in code)

    for season, pattern in (("2019", "*.tif"), ("2023", "class_id_*.tif")):
        path = sorted((data / "khdtk_maps" / season).glob(pattern))[0]
        product = gs.open_raster(path)
        assert len(product.class_id.gs.flags.classes) == 9
        assert product.class_id.gs.nodata == 255
