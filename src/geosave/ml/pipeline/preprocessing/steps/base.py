"""The step contracts: any step, and a step that changes each selected leaf."""

from abc import ABC, abstractmethod

import xarray as xr


class Step(ABC):
    """One preprocessing operation from a one-level tree to a one-level tree."""

    @abstractmethod
    def __call__(self, tree: xr.DataTree) -> xr.DataTree:
        """Return the tree after this operation."""


def select_leaves(tree: xr.DataTree, nodes: list[str] | None) -> list[str]:
    """Return the names of the leaves `nodes` selects, in tree order.

    Raises:
        KeyError: A name is not a leaf of the tree.
    """
    if nodes is None:
        return list(tree.children)
    for name in nodes:
        if name not in tree.children:
            raise KeyError(f"no leaf {name!r}; the tree has {list(tree.children)}")
    selected = []
    for name in tree.children:
        if name in nodes:
            selected.append(name)
    return selected


class LeafStep(Step):
    """Run one Dataset operation on each selected leaf; the other leaves stay.

    Args:
        nodes: Names of the leaves to change; None changes every leaf.
    """

    def __init__(self, nodes: list[str] | None = None) -> None:
        self.nodes = nodes

    def __call__(self, tree: xr.DataTree) -> xr.DataTree:
        """Return the tree with each selected leaf replaced by `apply` of it.

        Raises:
            KeyError: A name in `nodes` is not a leaf of the tree.
        """
        selected = select_leaves(tree, self.nodes)
        children = {}
        for name, child in tree.children.items():
            raster = child.to_dataset(inherit=False)
            if name in selected:
                raster = self.apply(raster)
            children[name] = xr.DataTree(raster)
        return xr.DataTree(xr.Dataset(attrs=tree.attrs), children=children)

    @abstractmethod
    def apply(self, raster: xr.Dataset) -> xr.Dataset:
        """Return one leaf's raster after this operation."""
