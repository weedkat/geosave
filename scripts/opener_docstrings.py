"""Generate literal, IDE-readable opener docstrings from typed option references."""

from __future__ import annotations

import argparse
import ast
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEODATA = ROOT / "src/geosave/geodata"
OPENERS = GEODATA / "io/openers.py"


def options(path: Path, name: str) -> str:
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )
    doc = ast.get_docstring(node) or ""
    result = doc.split("Attributes:\n", 1)[1].rstrip()
    for field in node.body:
        if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name):
            name = field.target.id
            annotation = ast.unparse(field.annotation)
            result = result.replace(f"    {name}:", f"    {name} ({annotation}):")
    return result


def generate() -> str:
    source = OPENERS.read_text()
    storage = (ROOT / "scripts/references/storage-options.txt").read_text().rstrip()
    raster = """Open one raster file or one stored group as a Dataset.

Args:
    source: Path, URL, or UPath ending in .tif, .tiff, .jp2, .png, .jpg,
        .jpeg, .zarr, .nc, .nc4, or .cdf. Signed URL queries are preserved.
    group: Zarr or NetCDF group path; None opens the root group.
        Child groups are not opened. Other formats do not accept a group.
    chunks: Dask chunk sizes: {} (default) uses backend-preferred chunks,
        "auto" uses Dask's target sizes, an integer or dimension mapping
        requests sizes, and None uses backend lazy indexing without Dask.
        Coordinate indexes may still be read eagerly.
    mask_and_scale: False (default) retains stored numbers. True masks
        nodata values and applies `scale_factor` and `add_offset`.
        Separate GDAL mask bands are ignored in both modes.
    storage_options: Filesystem configuration listed below. None uses the
        UPath's options and backend credential discovery.
    **options: Format-specific opening options listed below. Omitted keys
        use the installed backend's defaults unless explicitly stated.

Returns:
    Dataset for the file or selected group. Use `open_raster_tree` to open
    a Zarr or NetCDF hierarchy. File handles close with the result;
    `close()` releases them early, such as before overwriting the file.
    Opening does not reproject.

Raises:
    ValueError: Unsupported format or incompatible backend option.
    TypeError: A sequence is supplied instead of one path or URL.

Warns:
    UnreadMaskWarning: A GDAL mask band marks missing pixels. Read the
        mask with Rasterio to exclude those pixels.
"""
    vector = """Open one vector file as a native GeoDataFrame.

Args:
    source: Path, URL, or UPath ending in .geojson, .json, .gpkg, .parquet,
        or .geoparquet. Parquet must contain GeoParquet geometry metadata.
    columns: Attribute names to read; None (default) reads all. Geometry is
        retained even if omitted; [] reads only geometry.
    bbox: Optional (minx, miny, maxx, maxy) filter in the file's CRS.
        Selects intersecting features without clipping. GeoParquet requires
        spatial covering metadata; an unsupported filter raises instead of
        silently loading the entire table. Cannot combine with mask.
    storage_options: Filesystem configuration listed below. None uses the
        UPath's options and backend credential discovery.
    **options: Format-specific options listed below. Omitted keys use the
        installed backend's defaults unless explicitly stated.

Returns:
    GeoDataFrame retaining the file's CRS. STAC GeoParquet footer metadata
    is restored in attrs. Catalog asset hrefs are absolute; one a file
    stores relative is resolved against that file.

Raises:
    ValueError: Unsupported format, ambiguous GeoPackage layer, or invalid filter.
    TypeError: Unsupported or duplicated backend option.
"""
    for title, path, name, extra in [
        (
            "GeoTIFF / COG, JPEG2000, PNG and JPEG",
            GEODATA / "raster/io/geotiff.py",
            "GeoTIFFOpenOptions",
            "",
        ),
        ("Zarr", GEODATA / "raster/io/zarr.py", "ZarrOpenOptions", ""),
        ("NetCDF", GEODATA / "raster/io/netcdf.py", "NetCDFOpenOptions", ""),
    ]:
        raster += f"\n{title} options:\n{extra}{options(path, name)}\n"
    for title, path, name, extra in [
        ("GeoJSON", GEODATA / "vector/io/ogr.py", "OGROpenOptions", ""),
        (
            "GeoPackage",
            GEODATA / "vector/io/ogr.py",
            "OGROpenOptions",
            "    layer: Layer name; None requires exactly one layer.\n",
        ),
        (
            "GeoParquet / STAC GeoParquet",
            GEODATA / "vector/io/geoparquet.py",
            "GeoParquetOpenOptions",
            "",
        ),
    ]:
        vector += f"\n{title} options:\n{extra}{options(path, name)}\n"
    docs = {"open_raster": raster, "open_vector": vector}
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if isinstance(node, ast.FunctionDef) and node.name in docs:
            doc = node.body[0]
            literal = docs[node.name].rstrip() + "\n\n" + storage + "\n"
            replacement = (
                '    """' + textwrap.indent(literal, "    ").lstrip() + '    """\n'
            )
            lines[doc.lineno - 1 : doc.end_lineno] = [replacement]
    return "".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = generate()
    if args.check:
        if OPENERS.read_text() != result:
            raise SystemExit(
                "Opener docstrings are stale; run scripts/opener_docstrings.py"
            )
    else:
        OPENERS.write_text(result)
