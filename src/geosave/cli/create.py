"""`geosave create`: a training workspace with its launcher, README and run folders."""

import shutil
from pathlib import Path
from typing import Annotated

import typer

WORKSPACE_DIR = Path(__file__).parent / "workspace"
# Empty folders a run reads from and writes to; a wheel does not ship empty folders.
RUN_DIRS = ("configs", "data", "artifacts")


def create(
    name: Annotated[str, typer.Argument(help="Directory to create the workspace in.")],
    force: Annotated[
        bool,
        typer.Option("--force", help="Allow unrelated files in the destination."),
    ] = False,
) -> None:
    """Create a training workspace: launcher, README and run folders."""
    try:
        create_workspace(Path(name), force=force)
    except FileExistsError as error:
        raise typer.BadParameter(str(error)) from error


def create_workspace(root: Path, *, force: bool = False) -> None:
    """Copy the launcher and README into a workspace and create its run folders.

    Args:
        root: New or empty destination directory.
        force: Permit unrelated files already in the destination.

    Raises:
        FileExistsError: Destination is not empty, or holds a workspace file.
    """
    if root.exists() and not force and any(root.iterdir()):
        raise FileExistsError(
            f"{root} is not empty; pass --force to allow unrelated files."
        )

    # An installer can compile main.py into a sibling __pycache__ directory.
    files = sorted(path for path in WORKSPACE_DIR.iterdir() if path.is_file())

    conflicts = []
    for source in files:
        if (root / source.name).exists():
            conflicts.append(source.name)
    if conflicts:
        raise FileExistsError(
            f"Existing workspace files in {root}: {', '.join(conflicts)}"
        )

    root.mkdir(parents=True, exist_ok=True)

    for source in files:
        shutil.copyfile(source, root / source.name)

    for name in RUN_DIRS:
        (root / name).mkdir(exist_ok=True)
