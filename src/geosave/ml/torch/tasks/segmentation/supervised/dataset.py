"""The segmentation samples, and readers of paired image and label rasters.

```text
training sample     (inputs, target)
  inputs            {"image": (band, y, x) float32, <context name>: tensor}
  target            (y, x) int64 class IDs, ignore_index where unknown
evaluation tile     (tile, labels)
  tile              DataTree with one prepared leaf, "image", on the tile's grid
  labels            DataArray (y, x) int64 class IDs on the same grid
```
"""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

import geosave as gs
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor

InputSample = dict[str, torch.Tensor]
"""Named tensor arguments of one model call, such as `image` and its context."""

Sample = tuple[InputSample, torch.Tensor]
"""One labelled chip: the model's inputs and its `(y, x)` class IDs."""

Tile = tuple[xr.DataTree, xr.DataArray]
"""One labelled tile for evaluation: the prepared image tree and its class IDs."""


@runtime_checkable
class SampleDataset(Protocol):
    """A map-style dataset returning a segmentation `Sample`."""

    def __len__(self) -> int:
        """Return the number of samples."""
        ...

    def __getitem__(self, index: int) -> Sample:
        """Return one sample satisfying the selected model's input contract."""
        ...


@runtime_checkable
class TileDataset(Protocol):
    """A map-style dataset returning a segmentation `Tile`."""

    def __len__(self) -> int:
        """Return the number of tiles."""
        ...

    def __getitem__(self, index: int) -> Tile:
        """Return one prepared tile with its class IDs."""
        ...


def remap_codes(
    label: xr.DataArray, remap: dict[int, int], ignore_index: int
) -> xr.DataArray:
    """Return the class ID of every pixel of one label band.

    Pixels at the band's declared nodata were never observed and become
    `ignore_index`, whatever code they hold.

    Args:
        label: One integer band of source label codes.
        remap: Every source code mapped to its class ID or to `ignore_index`.
        ignore_index: Class ID excluded from loss and metrics.

    Returns:
        int64 class IDs on the band's grid.

    Raises:
        ValueError: A pixel holds a code `remap` does not list.
    """
    codes = label.to_numpy()
    class_ids = np.full(codes.shape, ignore_index, dtype="int64")
    listed = np.zeros(codes.shape, dtype=bool)
    for code, class_id in remap.items():
        matches = codes == code
        class_ids[matches] = class_id
        listed |= matches

    nodata = label.gs.nodata
    if nodata is not None:
        unobserved = codes == nodata
        class_ids[unobserved] = ignore_index
        listed |= unobserved

    if not listed.all():
        unlisted = np.unique(codes[~listed]).tolist()
        raise ValueError(f"label codes {unlisted} are not listed in remap")

    return xr.DataArray(
        class_ids, coords=label.coords, dims=label.dims, name="class_id"
    )


def read_tile(
    image_path: str,
    target_path: str,
    preprocessor: Preprocessor,
    remap: dict[int, int],
    ignore_index: int,
) -> Tile:
    """Return one image prepared as the pipeline prepares it, and its class IDs.

    Raises:
        ValueError: The target is off the image grid, or holds a code `remap`
            does not list.
    """
    image = gs.open_raster(image_path)
    labels = gs.open_raster(target_path)

    (tile,) = preprocessor(xr.DataTree.from_dict({"image": image}))
    if labels.gs.geobox != tile["image"].gs.to_dataset().gs.geobox:
        raise ValueError(
            "image and target must share one grid; align them before training"
        )

    (label,) = labels.data_vars.values()

    return tile, remap_codes(label, remap, ignore_index)


class RasterDataset(Dataset[Sample]):
    """Read one image and its aligned class labels per index, as training tensors.

    The input is one chip per index, each a pair of files on one grid:

    | File | Contract |
    | --- | --- |
    | image | One observation, bands as variables with dims `(y, x)` |
    | target | One integer band on the image's grid, holding source label codes |

    The preprocessor prepares the image as the release's pipeline will. `remap`
    turns every source code into a class ID or `ignore_index`; pixels at the
    target's declared nodata were never observed and become `ignore_index`.

    Args:
        images: Image files, in sample order. Paths and URLs use GeoSave I/O.
        targets: Label files in the corresponding order.
        preprocessor: The pipeline's preprocessor. It reads a tree with one
            leaf, `image`, and yields one temporal sample with an `image` leaf.
        remap: Every source label code mapped to its class ID, or to
            `ignore_index` for a code that is not trained, such as an
            unlabelled or cloud class. Codes may share a class ID.
        ignore_index: Class ID excluded from loss and metrics.
        context: Model input names mapped to the readers of their tensors,
            read beside the pixels. A reader is a name in
            `geosave.geodata.core.raster.utils.context.CONTEXT_READERS`, such as
            `{"centroid": "centroid"}`, or the import path of a function of the
            image Dataset.

    Raises:
        ValueError: The lists differ in length, or a read finds a target off
            the image grid or a label code `remap` does not list.

    Examples:
        # LightningCLI YAML:
        class_path: geosave.ml.torch.tasks.segmentation.supervised.RasterDataset
        init_args:
          images: [data/train/image.tif]
          targets: [data/train/label.tif]
          preprocessor:
            class_path: geosave.ml.Preprocessor
            init_args: {steps: [{class_path: processing.preprocessing.Reflectance}]}
          remap: {0: 255, 1: 0, 2: 1, 3: 1}  # unlabelled ignored; 2 and 3 merged
          ignore_index: 255
    """

    def __init__(
        self,
        images: list[str],
        targets: list[str],
        preprocessor: Preprocessor,
        remap: dict[int, int],
        ignore_index: int,
        context: dict[str, Callable[[xr.Dataset], torch.Tensor] | str] | None = None,
    ) -> None:
        if len(images) != len(targets):
            raise ValueError("images and targets must contain the same number of files")

        self.images = images
        self.targets = targets
        self.preprocessor = preprocessor
        self.remap = remap
        self.ignore_index = ignore_index
        self.context = {} if context is None else context

    def __len__(self) -> int:
        """Return the number of image/label pairs."""
        return len(self.images)

    def __getitem__(self, index: int) -> Sample:
        """Read one pair as model inputs and class IDs, before shared transforms."""
        tile, labels = read_tile(
            self.images[index],
            self.targets[index],
            self.preprocessor,
            self.remap,
            self.ignore_index,
        )

        pixels = tile["image"].gs.to_dataset()
        image, context = pixels.gs.to_tensor(dtype="float32", context=self.context)

        return {"image": image, **context}, torch.from_numpy(labels.to_numpy())


class RasterTileDataset(Dataset[Tile]):
    """Read one image tile and its aligned class labels per index, for evaluation.

    A tile is larger than a chip; the module chips it, runs the model and
    merges the logits back onto the tile before scoring them against its labels.

    Args:
        images: Image tiles, in tile order. Paths and URLs use GeoSave I/O.
        targets: Label tiles in the corresponding order.
        preprocessor: The pipeline's preprocessor, as for `RasterDataset`.
        remap: Every source label code mapped to its class ID or `ignore_index`.
        ignore_index: Class ID excluded from loss and metrics.

    Raises:
        ValueError: The lists differ in length, or a read finds a target off
            the image grid or a label code `remap` does not list.

    Examples:
        # LightningCLI YAML:
        class_path: geosave.ml.torch.tasks.segmentation.supervised.RasterTileDataset
        init_args:
          images: [data/val/image.tif]
          targets: [data/val/label.tif]
          preprocessor: {class_path: geosave.ml.Preprocessor, init_args: {steps: [...]}}
          remap: {0: 255, 1: 0, 2: 1}
          ignore_index: 255
    """

    def __init__(
        self,
        images: list[str],
        targets: list[str],
        preprocessor: Preprocessor,
        remap: dict[int, int],
        ignore_index: int,
    ) -> None:
        if len(images) != len(targets):
            raise ValueError("images and targets must contain the same number of files")

        self.images = images
        self.targets = targets
        self.preprocessor = preprocessor
        self.remap = remap
        self.ignore_index = ignore_index

    def __len__(self) -> int:
        """Return the number of image/label tiles."""
        return len(self.images)

    def __getitem__(self, index: int) -> Tile:
        """Read one tile, prepared, with its class IDs."""
        return read_tile(
            self.images[index],
            self.targets[index],
            self.preprocessor,
            self.remap,
            self.ignore_index,
        )
