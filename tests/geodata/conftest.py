from __future__ import annotations

import os
import uuid
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

from geosave.geodata.io import storage
from geosave.geodata.io.gdal_env import configure_gdal
from geosave.geodata.vector.catalog import create_catalog
from geosave.typing import StorageOptions
from geosave.utils.timespan import Timespan
from tests.conftest import build_dataset as build
from tests.conftest import build_tree, write_cogs


def flat(paths):
    """Flatten a native raster/group path inventory in its declared order."""
    from collections.abc import Mapping
    from os import PathLike

    from upath import UPath

    if isinstance(paths, (str, PathLike, UPath)):
        return [paths]
    values = paths.values() if isinstance(paths, Mapping) else paths
    result = []
    for value in values:
        result.extend(flat(value))
    return result


def raster_item(rasters, *, id, input_datetime, properties=None, collection=None):
    """Describe stored files on one Item covering the grids in the fixture."""
    from shapely.geometry import mapping
    from shapely.ops import unary_union

    from geosave.geodata.stac.item import StacItem

    footprints = []
    for _, source in rasters.values():
        footprints.append(source.gs.geobox.geographic_extent.geom)
    footprint = unary_union(footprints)
    entry = StacItem(
        id, None, None, input_datetime, dict(properties or {}), collection=collection
    )
    entry.geometry = mapping(footprint)
    entry.bbox = list(footprint.bounds)
    for key, (path, _) in rasters.items():
        entry.add_geotiff_asset(key, path)
    return entry


def create_file_items(
    files,
    *,
    id_format="{start:%Y%m%dT%H%M%S}_{lat:.4f}_{lon:.4f}",
    collection=None,
    datetime=None,
):
    """Yield the Items of files already written, describing each file where it is.

    `files` is a path, a sequence of paths grouped into one Item per date, or
    asset keys mapped to paths of one Item.
    """
    from collections.abc import Mapping
    from contextlib import ExitStack
    from datetime import datetime as DateTime

    import pystac

    from geosave.geodata.io.openers import open_raster

    with ExitStack() as opened:
        groups = {}
        paths = files.items() if isinstance(files, Mapping) else enumerate(flat(files))
        for key, path in paths:
            raster = opened.enter_context(open_raster(path))
            span = raster.gs.timespan or Timespan(
                DateTime(2025, 6, 1), DateTime(2025, 6, 1)
            )
            group = None if isinstance(files, Mapping) else span
            if not isinstance(files, Mapping):
                key = (
                    str(next(iter(raster.data_vars)))
                    if len(raster.data_vars) == 1
                    else "image"
                )
            groups.setdefault(group, {})[str(key)] = (path, raster, span)

        for assets in groups.values():
            paths = {}
            spans = []
            for key, (path, raster, span) in assets.items():
                paths[key] = path
                spans.append(span)
            start = min(span.start for span in spans)
            end = max(span.end for span in spans)
            if datetime is not None:
                if isinstance(datetime, tuple):
                    start, end = datetime
                else:
                    start = end = datetime
            raster = next(iter(assets.values()))[1]
            values = {"start": start, "end": end}
            centroid = raster.gs.geobox.extent.to_crs("EPSG:4326").centroid.coords[0]
            values.update(lon=centroid[0], lat=centroid[1])
            properties = {}
            instant = start if start == end else None
            if instant is None:
                properties = {
                    "start_datetime": start.isoformat(),
                    "end_datetime": end.isoformat(),
                }
            entry = raster_item(
                {key: (path, raster) for key, (path, raster, _) in assets.items()},
                id=id_format.format_map(values),
                input_datetime=instant,
                properties=properties,
                collection=collection.id
                if isinstance(collection, pystac.Collection)
                else collection,
            )
            if isinstance(collection, pystac.Collection):
                entry.set_collection(collection)
            yield entry


def create_test_collection(collection_id, *, description, **fields):
    """Return a Collection spanning the globe and all time, for fixture tables."""
    import pystac

    extent = pystac.Extent(
        pystac.SpatialExtent([[-180.0, -90.0, 180.0, 90.0]]),
        pystac.TemporalExtent([[None, None]]),
    )
    return pystac.Collection(collection_id, description, extent, **fields)


def item_table(paths, *, id=None, prefix=None, **options):
    """Describe native writer results with fixture-specific Item ids."""
    from collections.abc import Mapping
    from pathlib import PurePath

    selected = options.pop("collection", None)
    groups = paths if isinstance(paths, Mapping) else {selected: paths}
    items = []
    for collection, files in groups.items():
        for item in create_file_items(
            files, collection=collection, id_format=id or "fixture", **options
        ):
            name = (
                item.id if id else PurePath(next(iter(item.assets.values())).href).stem
            )
            item.id = name if prefix is None else f"{prefix}-{name}"
            items.append(item)
    return create_catalog(
        items,
        collections=[
            create_test_collection(key, description=key)
            for key in dict.fromkeys(item.collection_id for item in items)
            if key is not None
        ],
    )


def build_raster(
    *,
    crs: str = "EPSG:32749",
    times: int = 0,
    packed: bool = False,
    nodata: int | None = None,
) -> xr.Dataset:
    """Build one raster the way an adapter would.

    Args:
        crs: CRS of the two-by-two grid.
        times: Length of the time axis, or 0 for a timeless raster.
        packed: Give each variable CF packing over stored digital numbers.
        nodata: Override the missing code on both bands.

    Returns:
        Raster Dataset holding `red` and `nir` as uint16.

    Examples:
        >>> build_raster(times=2).red.dims
        ('time', 'y', 'x')
    """
    geobox = GeoBox.from_bbox(
        (500_000.0, 9_000_000.0, 500_020.0, 9_000_020.0),
        crs=crs,
        shape=(2, 2),
        tight=True,
    )
    coords = dict(xr_coords(geobox, always_yx=True))
    spatial_dims = ("y", "x")
    values = np.array([[1000, 2000], [3000, 0]], dtype="uint16")
    if times:
        coords["time"] = xr.DataArray(
            np.array(
                [f"2025-06-{day + 1:02d}" for day in range(times)],
                dtype="datetime64[ns]",
            ),
            dims="time",
        )
        block = np.broadcast_to(values, (times, 2, 2)).copy()
        dims = ("time", *spatial_dims)
    else:
        block = values
        dims = spatial_dims

    raw = xr.Dataset({"red": (dims, block), "nir": (dims, block)}, coords=coords)
    if packed:
        for name in raw.data_vars:
            raw[name].attrs.update(
                {
                    "scale_factor": np.float32(1e-4),
                    "add_offset": np.float32(0.0),
                    "_FillValue": np.uint16(0),
                }
            )
    if nodata is not None:
        for name in raw.data_vars:
            raw[name].gs.nodata = nodata
    return raw


@pytest.fixture
def raster() -> xr.Dataset:
    return build_raster()


@pytest.fixture
def tree() -> xr.DataTree:
    dated = build_raster(times=2)
    return build_tree({"optical": dated[["red"]], "infrared": dated[["nir"]]})


@pytest.fixture
def grid() -> GeoBox:
    return GeoBox.from_bbox(
        (300000, 5000000, 300640, 5000640), "EPSG:32633", resolution=10
    )


@pytest.fixture
def scene(grid):
    """Two dates of two uint16 bands with a fill value."""
    times = pd.to_datetime(["2025-06-01", "2025-06-11"])
    cube = np.arange(2 * grid.height * grid.width, dtype="uint16").reshape(
        2, *grid.shape
    )
    data = build(
        {"red": (("time", "y", "x"), cube), "nir": (("time", "y", "x"), cube + 1)},
        grid,
        time=times,
    )
    for name in data.data_vars:
        data[name].attrs["_FillValue"] = np.uint16(0)
    return data


@pytest.fixture
def label(grid):
    """One timeless uint8 class plane on the same grid."""
    return build({"label": (("y", "x"), np.ones(grid.shape, dtype="uint8"))}, grid)


def cog_template(name: str, *, dated: bool) -> str:
    """Spell, as a `to_cog` template, the layout one raster's files are expected in.

    A dated raster is a folder named after it holding one file per instant; an
    undated one is one file.
    """
    if dated:
        return f"{name}/{name}_{{time:%Y%m%dT%H%M%S}}.tif"
    return f"{name}.tif"


def tree_templates(rasters) -> dict[str, str]:
    """Give every collection's raster its `cog_template` relative to the destination."""
    templates = {}
    for name, raster in rasters.items():
        templates[name] = cog_template(name, dated="time" in raster.dims)
    return templates


def write_collection_cogs(rasters, root, templates=None) -> dict[str, list]:
    """Write each collection's raster as COGs, keyed by collection, as `item_table` takes them.

    A template naming `{variable}` writes a file per variable; otherwise every
    variable of a date shares one file, as one asset.
    """
    templates = templates or tree_templates(rasters)
    files = {}
    for name, raster in rasters.items():
        files[name] = write_cogs(raster, root, templates[name])
    return files


def titled(obj, title: str = "scene"):
    """Return a copy of a raster or tree whose root names its title."""
    copied = obj.copy()
    copied.attrs = {**obj.attrs, "title": title}
    return copied


def geobox(*, crs: str = "EPSG:32633", shape: tuple[int, int] = (8, 8)) -> GeoBox:
    """Build one grid for a raster-construction test.

    Args:
        crs: CRS the grid sits in.
        shape: Grid height and width in pixels.

    Returns:
        Grid of `shape` at ten-unit pixels.
    """
    left, bottom = 300_000.0, 5_000_000.0
    return GeoBox.from_bbox(
        (left, bottom, left + shape[1] * 10, bottom + shape[0] * 10),
        crs=crs,
        shape=shape,
        tight=True,
    )


@pytest.fixture
def two_grid_items(tmp_path):
    """Two dates of 10 m reflectance and 20 m classification on one footprint."""
    import geosave as gs

    grid = geobox(shape=(4, 4))
    dates = np.array(["2025-06-01", "2025-06-02"], dtype="datetime64[ns]")
    dims = ("time", "y", "x")
    pixels = np.arange(1, 33, dtype="uint16").reshape(2, 4, 4)
    fine = build(
        {"red": (dims, pixels), "nir": (dims, pixels + 1)},
        grid,
        time=dates,
    ).chunk(time=1)
    for name in fine.data_vars:
        fine[name].attrs.update(scale_factor=0.0001, _FillValue=np.uint16(0))
    fine.red.attrs.update(common_name="red", center_wavelength=0.665, units="1")
    fine.attrs["license"] = "CC-BY-4.0"

    classes = np.array([[[1, 1], [1, 2]], [[1, 2], [2, 2]]], dtype="uint8")
    coarse = build({"scl": (dims, classes)}, grid.zoom_out(2), time=dates, nodata=0)
    coarse.scl.gs.class_map = {1: "land", 2: "water"}

    collection = create_test_collection("optical", description="Optical")
    items = []
    for index in range(len(dates)):
        image = fine.isel(time=index)
        labels = coarse.isel(time=index)
        item = gs.stac.StacItem.from_ds(image)
        item.properties["eo:cloud_cover"] = [24.001125, 40.0][index]
        item.properties["platform"] = "sentinel-2b"
        folder = tmp_path / item.id
        image_path = image.gs.to_cog(folder / "image.tif", compress="DEFLATE")
        labels_path = labels.gs.to_cog(folder / "scl.tif")
        item.add_geotiff_asset("image", image_path)
        item.add_geotiff_asset("scl", labels_path)
        item.set_collection(collection)
        items.append(item)
    return items, fine, coarse


@pytest.fixture
def rows(scene, label, tmp_path):
    saved = write_collection_cogs({"optical": scene, "label": label}, tmp_path / "s0")
    return item_table(saved, prefix="s0")


@pytest.fixture
def torch():
    """Load torch only for tests that convert pixels to tensors."""
    return pytest.importorskip("torch")


_GDAL_KEYS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_DEFAULT_REGION",
    "AWS_S3_ENDPOINT",
    "AWS_VIRTUAL_HOSTING",
    "AWS_HTTPS",
    "GDAL_DISABLE_READDIR_ON_OPEN",
)


def _refuse(*args, **kwargs):
    raise AssertionError("pixels were computed")


def _s3_service() -> tuple[str, StorageOptions, str]:
    """Return the prefix, storage options and GDAL endpoint of an S3 service."""
    endpoint = os.environ["GEOSAVE_S3_ENDPOINT"]
    bucket = os.environ.get("GEOSAVE_S3_BUCKET", "predictions")
    options: StorageOptions = {
        "key": os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
        "secret": os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        "client_kwargs": {"endpoint_url": endpoint, "region_name": "us-east-1"},
        # S3-compatible gateways, Hugging Face's among them, address buckets as
        # path segments and do not parse the trailing checksums botocore sends.
        "config_kwargs": {
            "s3": {"addressing_style": "path"},
            "request_checksum_calculation": "when_required",
            "response_checksum_validation": "when_required",
        },
    }
    storage.create_upath(f"s3://{bucket}", options).mkdir(exist_ok=True)
    return f"s3://{bucket}", options, endpoint


def _hf_bucket() -> tuple[str, StorageOptions, str]:
    """Return the prefix, storage options and GDAL endpoint of an HF bucket."""
    return f"hf://buckets/{os.environ['GEOSAVE_HF_BUCKET']}", {}, "https://s3.hf.co"


@pytest.fixture(params=["s3", "hf"])
def remote(request):
    """Yield a unique remote prefix and its storage options, emptied afterwards."""
    variable = {"s3": "GEOSAVE_S3_ENDPOINT", "hf": "GEOSAVE_HF_BUCKET"}[request.param]
    if variable not in os.environ:
        pytest.skip(f"set {variable} to run against this service")
    root, options, endpoint = _s3_service() if request.param == "s3" else _hf_bucket()
    prefix = f"{root}/geosave-tests/{uuid.uuid4()}"

    # GDAL reads TIFFs itself, so it is told about the same service.
    before = {name: os.environ.get(name) for name in _GDAL_KEYS}
    address = urlsplit(endpoint)
    configure_gdal(
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        aws_default_region="us-east-1",
        aws_s3_endpoint=address.netloc,
        aws_virtual_hosting=False,
        aws_https=address.scheme == "https",
        gdal_disable_readdir_on_open="EMPTY_DIR",
    )
    try:
        yield prefix, options
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        folder = storage.create_upath(prefix, options)
        if folder.exists():
            folder.fs.rm(folder.path, recursive=True)


def assign_cells(raster, pairs):
    """Assign one start/end pair per time label."""
    periods = np.array(pairs, dtype="datetime64[ns]").reshape(*raster.time.shape, 2)
    return raster.assign_coords(
        start_datetime=(raster.time.dims, periods[..., 0]),
        end_datetime=(raster.time.dims, periods[..., 1]),
    )


def build_dated_raster() -> xr.Dataset:
    """Build a lazy two-date raster whose cells start before its first label.

    Labels carry nanoseconds, so a round trip that loses precision shows.
    """
    raster = build_raster(times=2).chunk(time=1)
    raster = raster.assign_coords(
        time=raster.time.copy(
            data=np.array(
                ["2025-01-10T10:30:00.123456789", "2025-01-20T10:30:00"],
                "datetime64[ns]",
            )
        )
    )
    return assign_cells(
        raster,
        [("2025-01-01", "2025-01-15"), ("2025-01-15", "2025-02-01")],
    ).chunk(time=1)


def build_stac_catalog() -> xr.DataTree:
    """Two Items of one collection, each with a 10 m and a 20 m asset, plus a timeless DEM."""
    fine = geobox(shape=(4, 4))
    coarse = fine.zoom_out(2)
    nodes = {"s2": xr.Dataset(attrs={"title": "s2"})}
    for day, value in (("2025-06-01", 1.0), ("2025-06-06", 2.0)):
        nodes[f"s2/{day}"] = xr.Dataset(coords={"time": np.datetime64(day, "ns")})
        nodes[f"s2/{day}/B04"] = build(
            {"B04": (("y", "x"), np.full((4, 4), value))}, fine
        )
        nodes[f"s2/{day}/B11"] = build(
            {"B11": (("y", "x"), np.full((2, 2), value))}, coarse
        )
    nodes["dem/cop/height"] = build({"height": (("y", "x"), np.zeros((4, 4)))}, fine)
    return xr.DataTree.from_dict(nodes)
