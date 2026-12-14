"""Read a plain table, such as a list of training tiles, into pandas."""

import pandas as pd

from geosave.geodata.utils.storage import create_upath
from geosave.typing import StorageOptions, URLPath

CSV_SUFFIXES = (".csv",)
PARQUET_SUFFIXES = (".parquet",)


def open_csv(
    source: URLPath, *, storage_options: StorageOptions | None = None
) -> pd.DataFrame:
    """Read a CSV file into a DataFrame, one row per line after the header."""
    with create_upath(source, storage_options).open("rb") as file:
        return pd.read_csv(file)


def open_parquet(
    source: URLPath, *, storage_options: StorageOptions | None = None
) -> pd.DataFrame:
    """Read a Parquet file into a DataFrame."""
    with create_upath(source, storage_options).open("rb") as file:
        return pd.read_parquet(file)
