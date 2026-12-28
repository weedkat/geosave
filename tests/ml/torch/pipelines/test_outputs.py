from datetime import UTC, datetime

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.delayed import delayed
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

import geosave as gs
from geosave.geodata.raster.xarray.transforms.temporal_windows import (
    concat_temporal_windows,
)
from geosave.ml.torch import RegressionOutput
from geosave.utils.timespan import Timespan
from tests.geodata.conftest import build_raster


def test_regression_preserves_each_named_variable_as_an_asset(tmp_path):
    grid = GeoBox.from_bbox(
        (500000, 9000000, 500060, 9000060), crs="EPSG:32749", shape=(6, 6)
    )
    image = xr.DataArray(
        np.ones(grid.shape, dtype="float32"), coords=xr_coords(grid), dims=("y", "x")
    )
    estimates = xr.Dataset({"height": image, "mass": image * 2})
    timespan = Timespan(datetime(2024, 1, 1), datetime(2024, 1, 31))
    output = RegressionOutput(
        estimates=concat_temporal_windows([estimates], [timespan])
    )

    catalog = output.to_stac_catalog(tmp_path)

    item = catalog.iloc[0].stac.to_item()
    assert set(item.assets) == {"height", "mass"}
    assert item.id == "T49LEL_111.000273_-9.046291_20240101T000000"
    end = datetime.fromisoformat(item.properties["end_datetime"])
    assert end == datetime(2024, 1, 31, tzinfo=UTC)
    with gs.open_raster(item.assets["mass"].href) as stored:
        np.testing.assert_array_equal(stored.mass, output.estimates.mass.isel(time=0))


def test_regression_catalog_checks_the_output_paths_before_writing(tmp_path):
    estimates = build_raster(times=2)[["red"]].rename(red="height").astype("float32")
    metadata = estimates.drop_vars("height").assign(confidence=0.7)
    with pytest.raises(ValueError, match="at least one estimate"):
        RegressionOutput(estimates=metadata).to_stac_catalog(tmp_path)

    output = RegressionOutput(estimates=estimates)
    with pytest.raises(ValueError, match="Repeated Item id"):
        output.to_stac_catalog(tmp_path, format_id="{start:%Y%m}")
    with pytest.raises(ValueError, match="component"):
        output.to_stac_catalog(tmp_path, format_id="../{start:%Y%m%d}")
    assert not list(tmp_path.iterdir())


def test_regression_replaces_the_catalog_only_after_all_assets_succeed(tmp_path):
    estimates = build_raster(times=2)[["red"]].rename(red="height").astype("float32")
    output = RegressionOutput(estimates=estimates)
    original = output.to_stac_catalog(tmp_path, format_id="height-{start:%Y%m%d}")
    assert original.id.tolist() == ["height-20250601", "height-20250602"]
    path = tmp_path / "catalog.parquet"
    previous = path.read_bytes()

    with pytest.raises(FileExistsError):
        output.to_stac_catalog(tmp_path)

    @delayed
    def unavailable():
        raise RuntimeError("second observation unavailable")

    interrupted = estimates.copy()
    missing = da.from_delayed(unavailable(), shape=(2, 2), dtype="float32")
    interrupted.height.data = da.stack([estimates.height.values[0] + 1, missing])
    with pytest.raises(RuntimeError, match="second observation unavailable"):
        RegressionOutput(estimates=interrupted).to_stac_catalog(
            tmp_path, overwrite=True
        )
    assert path.read_bytes() == previous

    RegressionOutput(estimates=estimates + 1).to_stac_catalog(tmp_path, overwrite=True)
    current = gs.open_vector(path)
    for rows, offset in [(original, 0), (current, 1)]:
        for i, item in enumerate(rows.stac.to_items()):
            with gs.open_raster(item.assets["height"].href) as stored:
                np.testing.assert_array_equal(
                    stored.height, estimates.height[i] + offset
                )
