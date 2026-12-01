"""Choose a starter from the installed catalog."""

import questionary as qu
import typer

from .prompts import prompt_select
from .templates import (
    find_training_package,
    get_methods,
    get_tasks,
    read_method_description,
)


def select_method(task: str | None, method: str | None) -> tuple[str, str | None]:
    """Prompt for missing choices, automatically selecting a task's sole method."""
    tasks = ["blank", *get_tasks()]
    if task is None:
        task = prompt_select("Select a task:", tasks)
    if task not in tasks:
        raise typer.BadParameter(
            f"Unknown task {task!r}. Choose from {', '.join(tasks)}."
        )
    if task == "blank":
        if method is not None:
            raise typer.BadParameter("A blank workspace has no training method.")
        return task, None

    methods = get_methods(task)
    if method is None:
        if len(methods) == 1:
            return task, methods[0]
        choices = [
            qu.Choice(name, value=name, description=read_method_description(task, name))
            for name in methods
        ]
        method = prompt_select(f"Select a training method for {task}:", choices)
    if method not in methods:
        raise typer.BadParameter(
            f"Unknown method {method!r} for {task!r}. Choose from {', '.join(methods)}."
        )
    return task, method


def select_training_source(
    task: str, method: str | None, copy_training: bool | None
) -> bool:
    """Prompt for where the training code lives when the method's code is in the library.

    Returns:
        True to copy the training code into the workspace.

    Raises:
        typer.BadParameter: `copy_training` is set for a starter that owns its training code.
    """
    if method is None or find_training_package(task, method) is None:
        if copy_training:
            raise typer.BadParameter(f"{task} has no library training code to copy.")
        return False

    if copy_training is not None:
        return copy_training

    choices = [
        qu.Choice("From the library: updates with geosave", value="library"),
        qu.Choice("Copied into this workspace: yours to edit", value="copy"),
    ]
    answer = prompt_select("Training code:", choices)

    return answer == "copy"
