"""Create a workspace, then train, release and map in it with the Train guide's configs."""

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from jsonargparse import ArgumentParser
from odc.geo.geobox import GeoBox
from typer.testing import CliRunner

import geosave as gs
from geosave.cli.create import create_workspace
from geosave.cli.main import app
from geosave.ml import AutoPipeline
from geosave.ml.torch import SegmentationPipeline
from geosave.ml.torch.tasks.segmentation.supervised import (
    SemSegDataModule,
    SemSegModule,
)
from tests.conftest import build_dataset

ROOT = Path(__file__).parents[2]
TRAIN_GUIDE = ROOT / "docs/guides/train.md"
CONFIGS = ROOT / "examples/configs"


def read_guide_block(title: str) -> str:
    """Return the code block of the Train guide titled `title`, as a user copies it."""
    lines = TRAIN_GUIDE.read_text().splitlines()

    start = next(i for i, line in enumerate(lines) if f'"{title}"' in line)
    if not lines[start].lstrip().startswith("```"):
        start = next(
            i for i in range(start, len(lines)) if lines[i].lstrip().startswith("```")
        )

    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "```")
    block = "\n".join(lines[start + 1 : end])

    return textwrap.dedent(block) + "\n"


def write_guide_workspace(root: Path, config: str) -> None:
    """Create a workspace holding the guide's table and one of its configs."""
    create_workspace(root)

    (root / "data/table.csv").write_text(read_guide_block("data/table.csv"))
    shutil.copy(CONFIGS / f"{config}.yaml", root / "configs")


def test_create_writes_the_launcher_readme_and_run_folders(tmp_path):
    root = tmp_path / "demo"

    result = CliRunner().invoke(app, ["create", str(root)])

    assert result.exit_code == 0, result.output
    for filename in (".env.example", ".gitignore", "README.md", "main.py"):
        assert (root / filename).is_file()
    for folder in ("configs", "data", "artifacts"):
        assert (root / folder).is_dir()
    assert not any((root / "configs").iterdir())


def test_force_permits_unrelated_files(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "project.yaml").write_text("user: [metadata]\n")
    runner = CliRunner()

    assert runner.invoke(app, ["create", str(root)]).exit_code == 2
    assert not (root / "main.py").exists()

    result = runner.invoke(app, ["create", str(root), "--force"])

    assert result.exit_code == 0, result.output
    assert (root / "project.yaml").read_text() == "user: [metadata]\n"


def test_force_reports_all_conflicts_before_copying(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "main.py").write_text("user code")
    (root / "README.md").write_text("user notes")

    result = CliRunner().invoke(app, ["create", str(root), "--force"])

    assert result.exit_code == 2
    assert "main.py" in result.output
    assert "README.md" in result.output
    assert sorted(p.name for p in root.iterdir()) == ["README.md", "main.py"]
    assert (root / "main.py").read_text() == "user code"


def test_segmentation_reflectance_keeps_the_ingestors_dates():
    config = yaml.safe_load((CONFIGS / "supervised.yaml").read_text())
    parser = ArgumentParser()
    parser.add_argument("--data", type=SemSegDataModule)
    parsed = parser.parse_object({"data": config["data"]})
    data = parser.instantiate_classes(parsed).data

    dates = np.array(["2025-06-01", "2025-06-14"], dtype="datetime64[ns]")
    grid = GeoBox.from_bbox((0, 0, 40, 40), crs="EPSG:32633", resolution=10)
    packed = np.full((4, 4), 6000, dtype="uint16")
    bands = {name: (("y", "x"), packed) for name in ("B02", "B03", "B04", "B08")}
    acquisitions = build_dataset(bands, grid).expand_dims(time=dates).chunk()
    for band in acquisitions.data_vars.values():
        band.attrs["scale_factor"] = 0.0001

    observations = data.ingestor(rasters={"image": acquisitions})
    image = data.preprocessor(observations.rasters)["image"]

    assert isinstance(image, xr.DataArray)
    assert image.dims == ("time", "band", "y", "x")
    xr.testing.assert_identical(image.time, acquisitions.time)
    assert image.dtype == np.float32
    np.testing.assert_allclose(image.sel(band="B08").values, 0.6)


# A small model without downloads stands in for the guide's pretrained one.
FAST_MODEL = {
    "encoder": "small_cnn",
    "decoder": "unet",
    "encoder_weights": None,
    "pretrained": False,
    "in_channels": 4,
    "input_size": 32,
}


@pytest.mark.slow
def test_a_segmentation_workspace_trains_releases_and_maps(tmp_path):
    write_guide_workspace(tmp_path, "supervised")

    # The rasters the guide's table lists: four bands of packed reflectance and their flags.
    grid = GeoBox.from_bbox((0, 0, 480, 480), crs="EPSG:32633", resolution=10)
    rows = pd.read_csv(tmp_path / "data/table.csv")
    for seed, (image_path, target_path) in enumerate(zip(rows.image, rows.target)):
        rng = np.random.default_rng(seed)

        bands = {}
        for band in ("B02", "B03", "B04", "B08"):
            bands[band] = (("y", "x"), rng.integers(0, 4000, (48, 48), dtype="uint16"))
        image = build_dataset(bands, grid)
        for variable in image.data_vars.values():
            variable.attrs.update(
                scale_factor=np.float32(0.0001), add_offset=np.float32(0)
            )

        flags = (bands["B08"][1] > 2000).astype("uint8")
        target = build_dataset({"flag": (("y", "x"), flags)}, grid)

        # The table's paths are relative to the table.
        (tmp_path / "data" / image_path).parent.mkdir(parents=True, exist_ok=True)
        image.gs.to_cog(tmp_path / "data" / image_path)
        target.gs.to_cog(tmp_path / "data" / target_path)

    overrides = {
        "model": {"init_args": {"model": {"init_args": FAST_MODEL}}},
        "data": {
            "init_args": {
                "chip_size": 32,
                "chip_overlap": 0.25,
                "merge_window": "hann",
                "num_workers": 0,
            }
        },
        "trainer": {"max_steps": 2, "max_epochs": 1, "accelerator": "cpu"},
    }
    (tmp_path / "configs/fast.yaml").write_text(yaml.safe_dump(overrides))

    result = subprocess.run(
        [
            sys.executable,
            "main.py",
            "fit",
            "--config",
            "configs/supervised.yaml",
            "--config",
            "configs/fast.yaml",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr

    # The release follows the Train guide.
    (checkpoint,) = tmp_path.glob("artifacts/*/version_0/checkpoints/last.ckpt")
    module = SemSegModule.load_from_checkpoint(checkpoint, weights_only=False)
    data = SemSegDataModule.load_from_checkpoint(checkpoint, weights_only=False)

    pipeline = AutoPipeline.from_training(module, data)
    pipeline.save_pretrained(tmp_path / "release")
    released = AutoPipeline.from_pretrained(tmp_path / "release", local_files_only=True)
    assert isinstance(released, SegmentationPipeline)

    # Ingested imagery is dated; a published Item needs the date.
    date = np.array(["2025-06-01"], dtype="datetime64[ns]")
    scene = gs.open_raster(tmp_path / "data/test/scene_d.tif").expand_dims(time=date)
    assert list(released.raster_sources) == ["image"]
    output = released(rasters=scene)
    catalog = output.publish(tmp_path / "maps")

    assert type(released.model) is type(module.model)
    assert output.class_ids.gs.flags.class_map == {
        0: "background",
        1: "target",
    }
    assert len(catalog) == 1
