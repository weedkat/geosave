"""Check the Explorer demo against its COGs with Rasterio and Shapely.

Run `uv run python scripts/verify_explorer_biomass.py`. Optionally pass
`--gedi PATH` to check a local, single-band GEDI agbd target in metres.
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.merge import merge

import geosave as gs
from geosave.geodata.viz.explore.analysis.biomass import measure_biomass
from geosave.geodata.viz.explore.layers.group import RasterGroup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.explorer_biomass import build_data, create_explorer  # noqa: E402


def read_passes(catalog: gpd.GeoDataFrame):
    """Merge source COGs in catalog order on the union of their native grids."""
    footprints = []
    for asset in catalog.assets:
        with rasterio.open(asset["biomass"]["href"]) as source:
            footprints.append(shapely.box(*source.bounds))
    bounds = shapely.union_all(footprints).bounds

    passes = []
    transform = None
    for _, items in catalog.groupby("pass_id"):
        paths = [asset["biomass"]["href"] for asset in items.assets]
        mosaic, transform = merge(paths, bounds=bounds, method="first", masked=True)
        passes.append(
            {
                "start": items.start_datetime.fillna(items.datetime).min(),
                "end": items.end_datetime.fillna(items.datetime).max(),
                "sources": ", ".join(items.id),
                "pixels": mosaic[0].filled(np.nan),
            }
        )
    assert len(passes) == 6 and transform is not None
    return pd.DataFrame(passes).sort_values("start"), transform


def cell_areas(polygon, transform, shape) -> np.ndarray:
    """Intersect the native UTM cells with one district, in square metres."""
    row, col = np.indices(shape)
    left, top = transform * (col, row)
    right, bottom = transform * (col + 1, row + 1)
    cells = shapely.box(left, bottom, right, top)

    # Only boundary cells need geometry intersections.
    shapely.prepare(polygon)
    inside = shapely.covers(polygon, cells)
    boundary = ~inside & shapely.intersects(polygon, cells)
    area = inside * abs(transform.a * transform.e)
    area[boundary] = shapely.area(shapely.intersection(polygon, cells[boundary]))
    return area


def observations(passes: pd.DataFrame, freq: str | None, method: str):
    """Assign each pass once, by its start, including multi-day predictions."""
    if freq is None:
        yield from passes.itertuples(index=False, name=None)
        return

    for start, batch in passes.set_index("start").resample(
        freq, closed="left", label="left"
    ):
        end = pd.date_range(start, periods=2, freq=freq)[1]
        values = np.full(passes.pixels.iloc[0].shape, np.nan)
        if method == "first":
            for pixels in batch.pixels:
                values = np.where(np.isfinite(values), values, pixels)
        elif not batch.empty:
            # Average pass mosaics at each cell before measuring the polygon.
            stack = np.stack(batch.pixels.to_list())
            valid = np.isfinite(stack)
            counts = valid.sum(axis=0)
            totals = np.where(valid, stack, 0).sum(axis=0, dtype="float64")
            np.divide(totals, counts, out=values, where=counts > 0)

        yield start, end, ", ".join(batch.sources), values


def reference_series(mosaics, area, polygon_ha, unit) -> pd.DataFrame:
    """Weight each valid measurement by its area within the district."""
    rows = []
    for start, end, sources, values in mosaics:
        valid = np.isfinite(values)
        weights = area[valid]
        observed_ha = weights.sum() / 10_000
        mean = np.average(values[valid], weights=weights) if observed_ha else np.nan
        rows.append(
            {
                "start": start,
                "end": end,
                "sources": sources,
                "unit": unit,
                "mean": mean,
                "observed_ha": observed_ha,
                "polygon_ha": polygon_ha,
                "coverage": observed_ha / polygon_ha,
            }
        )
    return pd.DataFrame(rows)


def verify_series(series: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Compare measurements, source identity and every UTC interval, including gaps."""
    assert len(series) == len(expected)
    for key in ("start", "end"):
        np.testing.assert_array_equal(
            pd.to_datetime(series[key], utc=True),
            pd.to_datetime(expected[key], utc=True),
        )
    for key in ("sources", "unit"):
        np.testing.assert_array_equal(series[key], expected[key])
    for key in ("mean", "observed_ha", "polygon_ha", "coverage"):
        np.testing.assert_allclose(
            series[key],
            expected[key],
            rtol=1e-7,
            atol=1e-9,
            equal_nan=True,
            err_msg=key,
        )


def verify_demo() -> None:
    """Check every district against the same six observations on the original grid."""
    catalog, districts = build_data()
    passes, transform = read_passes(catalog)
    with rasterio.open(catalog.assets.iloc[0]["biomass"]["href"]) as source:
        polygons = districts.to_crs(source.crs).geometry
        unit = source.units[0]

    explorer = create_explorer()
    try:
        assert not explorer.added_layers and not explorer.tables["Items"].selection
        # Check the rows backwards to verify that mosaic priority follows the catalog.
        explorer.tables["Items"].selection = list(reversed(range(len(catalog))))
        group = explorer.active_layer
        assert isinstance(group, RasterGroup)
        assert (group.freq, group.method) == ("D", "first")
        for index, name in enumerate(districts["name"]):
            group.clip_to(districts.iloc[[index]], name=name)
            polygon = polygons.iloc[index]
            area = cell_areas(polygon, transform, passes.pixels.iloc[0].shape)

            for freq, method in [
                ("D", "first"),
                (None, "first"),
                ("W-MON", "mean"),
                ("MS", "first"),
                ("MS", "mean"),
                ("YS", "mean"),
            ]:
                group.freq = freq
                group.method = method
                mosaics = observations(passes, freq, method)
                expected = reference_series(mosaics, area, polygon.area / 10_000, unit)
                verify_series(group.biomass_series(), expected)

                label = f"{freq} {method}" if freq else "original passes"
                count = len(expected)
                rows = "1 row" if count == 1 else f"{count} rows including gaps"
                print(f"Verified {name} · {label} · {rows}")
                print(expected[expected.sources != ""].to_string(index=False))
    finally:
        explorer.close()


def verify_gedi(path: Path) -> None:
    """Compare a sparse GEDI target to a direct full-footprint masked read."""
    with rasterio.open(path) as source:
        values = source.read(1, masked=True).compressed()
        density = values.astype("float64") * source.scales[0] + source.offsets[0]
        footprint = shapely.box(*source.bounds)
        region = gpd.GeoDataFrame(geometry=[footprint], crs=source.crs)
        density = density[np.isfinite(density)]
        coverage = len(density) / (source.width * source.height)

    with gs.open_raster(path, mask_and_scale=True) as target:
        result = measure_biomass(target.agbd, region)
    np.testing.assert_allclose(result.mean, density.mean())
    np.testing.assert_allclose(result.coverage, coverage)
    np.testing.assert_allclose(result.observed_ha, coverage * footprint.area / 10_000)
    print(
        f"Verified GEDI target at {result.mean:.6f} Mg/ha over "
        f"{result.observed_ha:.2f} of {result.polygon_ha:.2f} ha ({coverage:.2%})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gedi", type=Path)
    args = parser.parse_args()

    verify_demo()
    if args.gedi is not None:
        verify_gedi(args.gedi)
