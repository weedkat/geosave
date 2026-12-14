"""Cleanup for Param callbacks registered on other objects."""

from param.parameterized import Watcher


def unwatch_all(watchers: list[Watcher]) -> None:
    """Detach each callback from its source and release the source references."""
    for watcher in watchers:
        watcher.inst.param.unwatch(watcher)

    watchers.clear()
