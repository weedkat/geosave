"""Exercise the same project files and imports that a workspace user receives."""

import os
import subprocess
import sys

import pytest

from geosave.cli.core import templates
from geosave.cli.core.workspace import create_workspace


def test_overlapping_starter_sources_are_reported_before_writing(tmp_path, monkeypatch):
    common = tmp_path / "common"
    tasks = tmp_path / "tasks"
    task_common = tasks / "test/common"
    recipe = tasks / "test/methods/example"
    for directory in (common, task_common, recipe):
        directory.mkdir(parents=True)
    (common / "main.py").write_text("common")
    (recipe / "description.txt").write_text("Example")
    (task_common / "main.py").write_text("overlap")
    monkeypatch.setattr(templates, "COMMON_DIR", common)
    monkeypatch.setattr(templates, "TASKS_DIR", tasks)
    root = tmp_path / "demo"
    with pytest.raises(ValueError, match="main.py"):
        create_workspace(root, "test", "example")
    assert not root.exists()


def test_workspace_copies_binary_and_text_files_verbatim(tmp_path, monkeypatch):
    source = tmp_path / "common"
    source.mkdir()
    data = b"\xff\x00modules.segmentation.example"
    (source / "asset").write_bytes(data)
    monkeypatch.setattr(templates, "COMMON_DIR", source)
    root = tmp_path / "demo"
    create_workspace(root)
    assert (root / "asset").read_bytes() == data


@pytest.mark.slow
def test_the_blank_skeleton_runs_one_train_and_validation_batch(tmp_path):
    create_workspace(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "main.py",
            "fit",
            "--config",
            "configs/train.yaml",
            "--trainer.fast_dev_run",
            "1",
            "--trainer.accelerator",
            "cpu",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr


def test_walkthrough_runs_without_model_or_external_service(tmp_path):
    create_workspace(tmp_path, "segmentation", "supervised")
    result = subprocess.run(
        [sys.executable, "scripts/prepare_example.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "B08" in result.stdout
    assert "0.6" in result.stdout


# The datasets a workspace user writes where the library has no reader,
# typed with the contract of the task's supervised method.
USER_DATASETS = """
from torch.utils.data import Dataset

from {module} import Sample


class MyDataset(Dataset):
    def __init__(self, split: str) -> None:
        self.split = split

    def __len__(self) -> int:
        return 0

    def __getitem__(self, index: int) -> Sample:
        raise IndexError(index)


class MyUnlabeledDataset(Dataset):
    def __len__(self) -> int:
        return 0

    def __getitem__(self, index: int) -> {unlabeled}:
        raise IndexError(index)
"""
SAMPLE_PACKAGES = {
    "classification": "classification.supervised",
    "pretraining": "pretraining.mim",
    "regression": "regression.supervised",
    "segmentation": "segmentation.supervised",
}


def write_user_datasets(root, task: str) -> None:
    # A dataset imports its sample type from the package whose DataModule checks it:
    # the copied `training` when it defines one, else the library.
    module = f"geosave.ml.torch.tasks.{SAMPLE_PACKAGES[task]}"
    copied = root / "training" / "__init__.py"
    if copied.is_file() and '"Sample"' in copied.read_text():
        module = "training"

    unlabeled = "Sample"
    if task in ("regression", "segmentation"):
        unlabeled = "InputSample"
    source = USER_DATASETS.format(module=module, unlabeled=unlabeled)
    if unlabeled == "InputSample":
        source = source.replace("import Sample", "import InputSample, Sample")
    (root / "datasets.py").write_text(source)


@pytest.mark.slow
def test_every_recipe_instantiates_from_its_generated_config(tmp_path):
    script = """
import os
from pathlib import Path
import yaml
from geosave.ml.torch.cli import GeosaveCLI

config = yaml.safe_load(Path(f"configs/{os.environ['METHOD']}.yaml").read_text())
config["trainer"] = {
    "accelerator": "cpu", "devices": 1, "logger": False,
    "enable_checkpointing": False, "enable_progress_bar": False,
}
config["data"]["init_args"]["num_workers"] = 0
cli = GeosaveCLI(
    run=False, args=config, save_config_callback=None,
    auto_configure_optimizers=False, subclass_mode_model=True, subclass_mode_data=True,
)
owner = "training." if Path("training").is_dir() else "geosave.ml.torch.tasks."
assert type(cli.model).__module__.startswith(owner)
assert type(cli.datamodule).__module__.startswith(owner)
"""
    for task in templates.get_tasks():
        for method in templates.get_methods(task):
            copy_options = [False]
            if templates.find_training_package(task, method) is not None:
                copy_options.append(True)

            for copy_training in copy_options:
                root = tmp_path / task / method / str(copy_training)
                create_workspace(root, task, method, copy_training=copy_training)
                if "datasets." in (root / "configs" / f"{method}.yaml").read_text():
                    write_user_datasets(root, task)

                result = subprocess.run(
                    [sys.executable, "-c", script],
                    cwd=root,
                    env=dict(os.environ, METHOD=method),
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                assert result.returncode == 0, f"{task}/{method}: {result.stderr}"


def test_tool_caches_beside_starter_files_are_not_copied(tmp_path, monkeypatch):
    source = tmp_path / "common"
    (source / ".ruff_cache").mkdir(parents=True)
    (source / ".ruff_cache" / "CACHEDIR.TAG").write_text("cache")
    (source / "main.py").write_text("main")
    monkeypatch.setattr(templates, "COMMON_DIR", source)
    monkeypatch.setattr(templates, "BLANK_DIR", tmp_path / "blank")
    (tmp_path / "blank").mkdir()
    root = tmp_path / "demo"

    create_workspace(root)

    assert sorted(path.name for path in root.iterdir()) == ["main.py"]
