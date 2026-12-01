"""Copy a bundled starter into a user-owned directory."""

import shutil
from contextlib import ExitStack, suppress
from pathlib import Path

from .templates import starter_entries, training_entries


def create_workspace(
    root: Path,
    task: str = "blank",
    method: str | None = None,
    *,
    copy_training: bool = False,
    force: bool = False,
) -> None:
    """Copy shared startup, task processing, and the selected training kit.

    Args:
        root: New or empty destination directory.
        task: Catalog task name, or `blank` for the skeleton: configs and
            editable training code.
        method: Selected method for a task.
        copy_training: Copy the method's Lightning package from the library into
            `training/` and point the configs at it, so the project can edit it.
        force: Permit unrelated files already in the destination.

    Raises:
        ValueError: Unknown starter, overlapping files in the catalog, or
            `copy_training` for a method without library training code.
        FileExistsError: Destination is occupied or a starter path would collide.
    """
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise FileExistsError(f"{root} is not a destination directory.")
    if root.is_dir() and not force and any(root.iterdir()):
        raise FileExistsError(
            f"{root} is not empty; pass --force to allow unrelated files."
        )

    entries = starter_entries(task, method)
    if copy_training and method is not None:
        entries.update(training_entries(task, method))
    conflicts = []
    for relative, source in sorted(entries.items()):
        destination = root / relative
        if destination.is_symlink() or (
            destination.exists() and not (destination.is_dir() and source.is_dir())
        ):
            conflicts.append(str(relative))
    if conflicts:
        raise FileExistsError(
            f"Existing starter paths in {root}: {', '.join(conflicts)}"
        )

    # Only roll back entries created by this invocation, including incomplete files.
    with ExitStack() as rollback:
        if not root.exists():
            root.mkdir(parents=True)
            rollback.callback(_remove_empty_directory, root)
        for relative, source in sorted(entries.items()):
            destination = root / relative
            if source.is_dir():
                if not destination.exists():
                    destination.mkdir()
                    rollback.callback(_remove_empty_directory, destination)
                continue
            with source.open("rb") as source_file, destination.open("xb") as output:
                rollback.callback(destination.unlink, missing_ok=True)
                shutil.copyfileobj(source_file, output)
            shutil.copymode(source, destination)

        if copy_training and method is not None:
            point_configs_at_training(root, task, method)

        rollback.pop_all()


def point_configs_at_training(root: Path, task: str, method: str) -> None:
    """Replace the library package path in the workspace configs with `training`."""
    library_path = f"geosave.ml.torch.tasks.{task}.{method.replace('-', '_')}."

    for config in (root / "configs").glob("*.yaml"):
        text = config.read_text()
        config.write_text(text.replace(library_path, "training."))


def _remove_empty_directory(directory: Path) -> None:
    # Another writer may have placed a file here since it was created.
    with suppress(OSError):
        directory.rmdir()
