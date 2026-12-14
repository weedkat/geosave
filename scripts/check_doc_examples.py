"""Run the docs' executable examples, and optionally refresh their figures.

A plain ```python fence is executable: a page's fences run in order, in one
namespace, in a folder holding the sample rasters. A fence with a title needs
the network, credentials or user files, and is skipped.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
import time
from contextlib import chdir
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SAMPLES = ("sample-scene.tif", "training-image.tif", "training-labels.tif")

# Plot objects saved as figures, by page and variable.
FIGURES = {
    "index.md": {"preview": "home-preview.png"},
    "get-started/quickstart.md": {"ndvi_plot": "first-raster-ndvi.png"},
}


def find_pages() -> list[str]:
    """Include the repository README and pages with executable examples."""
    pages = ["../README.md"]
    for path in sorted(DOCS.rglob("*.md")):
        if "```python\n" in path.read_text():
            pages.append(str(path.relative_to(DOCS)))
    return pages


def read_example(page: str) -> str:
    """Return a page's executable fences as one script."""
    text = (DOCS / page).read_text()
    blocks = re.findall(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    return "\n".join(blocks)


def save_figures(page: str, values: dict) -> None:
    """Save the page's plot objects to `docs/assets`."""
    import holoviews as hv

    for name, filename in FIGURES.get(page, {}).items():
        hv.save(values[name], DOCS / "assets" / filename, backend="matplotlib", dpi=140)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", nargs="*", help="Pages to run; all by default")
    parser.add_argument("--figures", action="store_true", help="Refresh figures")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="geosave-docs-") as directory:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(directory) / "matplotlib"))
        for page in args.pages or find_pages():
            with tempfile.TemporaryDirectory(dir=directory) as workdir, chdir(workdir):
                for name in SAMPLES:
                    shutil.copy(DOCS / "assets" / name, workdir)

                started = time.monotonic()
                values = {"__name__": "__main__"}
                exec(compile(read_example(page), page, "exec"), values)
                if args.figures:
                    save_figures(page, values)
                print(f"PASS {page} ({time.monotonic() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
