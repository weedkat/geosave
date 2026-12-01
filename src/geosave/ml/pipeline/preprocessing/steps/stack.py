"""Merge several leaves into one new leaf."""

import xarray as xr

from geosave.geodata.core.conventions import TIME_COORDINATE

from .base import Step, select_leaves


class Stack(Step):
    """Merge the selected leaves' variables into one new leaf with `DataTree.gs.merge`.

    The new leaf takes the place of the first selected leaf; the other leaves
    stay. Collections disagree on their Dataset attrs, such as their STAC
    collection, so the new leaf keeps only the attrs they share. Grids must agree, each variable name may occur once, and every
    dated leaf must carry the same `time` labels, so leaves observed on their
    own dates are composited onto the same bins first.

    Args:
        name: Name of the new leaf, such as the model input it is.
        nodes: Names of the leaves to stack; None stacks every leaf.

    Raises:
        ValueError: Fewer than two leaves to stack.

    Examples:
        >>> image = Stack("image", nodes=["s2", "s1"])(monthly)
    """

    def __init__(
        self,
        name: str,
        *,
        nodes: list[str] | None = None,
    ) -> None:
        if nodes is not None and len(nodes) < 2:
            raise ValueError(f"Stack needs at least two leaves; got {nodes}")
        self.name = name
        self.nodes = nodes

    def __call__(self, tree: xr.DataTree) -> xr.DataTree:
        """Return the tree with the selected leaves replaced by the stacked leaf.

        Raises:
            KeyError: A name in `nodes` is not a leaf of the tree.
            ValueError: The dated leaves carry different `time` labels, or the
                new leaf's name is taken by a leaf that is not stacked.
            RasterValidationError: As for `DataTree.gs.merge`.
        """
        selected = select_leaves(tree, self.nodes)
        if self.name in tree.children and self.name not in selected:
            raise ValueError(f"the tree already has a leaf {self.name!r}")
        self.check_times(tree, selected)

        stacked_children = {}
        for name in selected:
            stacked_children[name] = xr.DataTree(
                tree.children[name].to_dataset(inherit=False)
            )
        stacked = xr.DataTree(children=stacked_children).gs.merge(
            combine_attrs="drop_conflicts"
        )

        children = {}
        for name, child in tree.children.items():
            if name == selected[0]:
                children[self.name] = xr.DataTree(stacked.to_dataset())
            elif name not in selected:
                children[name] = xr.DataTree(child.to_dataset(inherit=False))
        return xr.DataTree(xr.Dataset(attrs=tree.attrs), children=children)

    def check_times(self, tree: xr.DataTree, selected: list[str]) -> None:
        """Refuse dated leaves whose `time` labels differ.

        Raises:
            ValueError: Two dated leaves carry different `time` labels.
        """
        first = None
        for name in selected:
            raster = tree.children[name].to_dataset(inherit=False)
            if TIME_COORDINATE not in raster.dims:
                continue
            times = raster.indexes[TIME_COORDINATE]
            if first is None:
                first = (name, times)
                continue
            if not times.equals(first[1]):
                raise ValueError(
                    f"Stack needs the same time labels in every dated leaf: "
                    f"{first[0]!r} has {len(first[1])} from {first[1][0]:%Y-%m-%d}, "
                    f"{name!r} has {len(times)} from {times[0]:%Y-%m-%d}; "
                    f"composite them onto the same bins first"
                )
