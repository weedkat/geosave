"""Sync only the format sections of open_raster and open_vector with their TypedDicts."""

import argparse
import ast
from pathlib import Path
from textwrap import indent

ROOT = Path(__file__).resolve().parents[1]
GEODATA = ROOT / "src/geosave/geodata"
OPENERS = GEODATA / "io/openers.py"


def options(path: str, name: str) -> str:
    node = next(
        n
        for n in ast.parse((GEODATA / path).read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )
    doc = ast.get_docstring(node) or ""
    result = doc.split("Attributes:\n", 1)[1].rstrip()
    for field in node.body:
        if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name):
            key = field.target.id
            annotation = ast.unparse(field.annotation)
            if f"    {key}:" not in result:
                raise ValueError(f"Missing description for {name}.{key} in {path}")
            result = result.replace(f"    {key}:", f"    {key} ({annotation}):")
    return result


def generate(source: str) -> str:
    sections = {
        "GeoTIFF / COG, JPEG2000, PNG and JPEG": options(
            "raster/io/geotiff.py", "GeoTIFFOpenOptions"
        ),
        "Zarr": options("raster/io/zarr.py", "ZarrOpenOptions"),
        "NetCDF": options("raster/io/netcdf.py", "NetCDFOpenOptions"),
        "GeoJSON and GeoPackage": (
            "    layer: GeoPackage only. Omit when the file contains a single layer.\n"
            + options("vector/io/ogr.py", "OGROpenOptions")
        ),
        "GeoParquet / STAC GeoParquet": options(
            "vector/io/geoparquet.py", "GeoParquetOpenOptions"
        ),
    }
    lines = source.splitlines(keepends=True)
    for title, fields in sections.items():
        start = lines.index(f"    {title} options:\n") + 1
        end = start
        while lines[end].startswith("        "):
            end += 1
        lines[start:end] = [indent(fields, "    ") + "\n"]
    return "".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail on stale options without writing"
    )
    args = parser.parse_args()
    source = OPENERS.read_text()
    result = generate(source)
    if result != source:
        if args.check:
            raise SystemExit(
                "Run uv run python scripts/opener_docstrings.py to refresh opener options"
            )
        OPENERS.write_text(result)
