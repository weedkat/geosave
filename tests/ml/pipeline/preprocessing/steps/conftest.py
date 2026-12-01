import pandas as pd
import xarray as xr

from tests.geodata.sampling.conftest import GRID, build_scene


def build_two_collections() -> xr.DataTree:
    """Decoded s2 and s1 leaves observed on their own dates, and a static dem."""
    s2 = build_scene(GRID, pd.to_datetime(["2024-07-08", "2024-08-05"]))
    s1 = build_scene(GRID, pd.to_datetime(["2024-07-12", "2024-08-09"]))
    s1 = s1.rename(red="VV", nir="VH")
    dem = build_scene(GRID, None)[["red"]].rename(red="elevation")
    return xr.DataTree.from_dict({"s2": s2, "s1": s1, "dem": dem})
