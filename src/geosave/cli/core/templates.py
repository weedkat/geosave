"""Discover the task starters shipped with GeoSave."""

from pathlib import Path

TEMPLATES_DIR = Path(__file__).parents[3] / "templates"
COMMON_DIR = TEMPLATES_DIR / "common"
# The skeleton a blank workspace adds to the common files: configs and training code.
BLANK_DIR = TEMPLATES_DIR / "blank"
TASKS_DIR = TEMPLATES_DIR / "tasks"

# Caches that tools leave beside source files; a workspace never receives them.
CACHE_DIRS = {
    "__pycache__",
    ".ipynb_checkpoints",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
}

# The library's Lightning tasks, one package per task and method.
LIBRARY_TASKS_DIR = Path(__file__).parents[2] / "ml" / "torch" / "tasks"


def get_tasks() -> list[str]:
    """Return the task names that offer training methods."""
    return sorted(task.name for task in TASKS_DIR.iterdir() if get_methods(task.name))


def get_methods(task: str) -> list[str]:
    """Return this task's method names, listing supervised first when available."""
    descriptions = (TASKS_DIR / task / "methods").glob("*/description.txt")
    return sorted(
        (path.parent.name for path in descriptions if path.is_file()),
        key=lambda name: (name != "supervised", name),
    )


def read_method_description(task: str, method: str) -> str:
    """Return the description shown in the method selector."""
    path = TASKS_DIR / task / "methods" / method / "description.txt"
    return path.read_text().strip()


def starter_entries(task: str, method: str | None) -> dict[Path, Path]:
    """Map destination-relative names to the bundled files and directories to copy."""
    sources = [COMMON_DIR]
    if task == "blank":
        if method is not None:
            raise ValueError("A blank workspace has no training method.")
        sources.append(BLANK_DIR)
    else:
        if task not in get_tasks() or method is None or method not in get_methods(task):
            raise ValueError(f"Unknown training starter: {task}/{method}.")
        task_common = TASKS_DIR / task / "common"
        if task_common.is_dir():
            sources.append(task_common)
        sources.append(TASKS_DIR / task / "methods" / method)

    entries: dict[Path, Path] = {}
    for source in sources:
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if CACHE_DIRS.intersection(relative.parts):
                continue
            if relative == Path("description.txt"):
                continue
            previous = entries.get(relative)
            if previous is not None and not (previous.is_dir() and path.is_dir()):
                raise ValueError(f"Starter sources overlap at {relative}.")
            entries[relative] = path
    return entries


def find_training_package(task: str, method: str) -> Path | None:
    """Return the library package of a task's method, or None when the starter owns its training code."""
    package = LIBRARY_TASKS_DIR / task / method.replace("-", "_")
    if not package.is_dir():
        return None

    return package


def training_entries(task: str, method: str) -> dict[Path, Path]:
    """Map `training/<file>` to each source file of a method's library package.

    Raises:
        ValueError: The method's training code is not a library package.
    """
    package = find_training_package(task, method)
    if package is None:
        raise ValueError(f"{task}/{method} has no library training code to copy.")

    entries = {Path("training"): package}
    for path in package.rglob("*"):
        relative = path.relative_to(package)
        if CACHE_DIRS.intersection(relative.parts):
            continue
        entries[Path("training") / relative] = path

    return entries
