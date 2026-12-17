"""Run plain Python fences in README.md and docs, skipping titled examples.

Each page gets a fresh working directory and shares variables across its fences.
"""

import argparse
import os
import re
import shutil
import sys
import tempfile
from contextlib import chdir
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SAMPLES = ("sample-scene.tif", "training-image.tif", "training-labels.tif")
FIGURES = {
    DOCS / "index.md": ("preview", "home-preview.png"),
    DOCS / "get-started/quickstart.md": ("ndvi_plot", "first-raster-ndvi.png"),
}
PYTHON = re.compile(r"^```python\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


def run_page(path: Path, directory: str, figures: bool) -> int:
    if DOCS / "examples" in path.parents:
        return 0  # Rendered notebook cells are display-only.
    text = path.read_text()
    blocks = list(PYTHON.finditer(text))
    if not blocks:
        return 0

    with tempfile.TemporaryDirectory(dir=directory) as workdir, chdir(workdir):
        for name in SAMPLES:
            shutil.copy(DOCS / "assets" / name, workdir)

        # Model configs import classes defined in earlier blocks by their class path.
        previous = sys.modules["__main__"]
        page = ModuleType("__main__")
        values = vars(page)
        sys.modules["__main__"] = page
        try:
            for block in blocks:
                # Keep traceback line numbers aligned with the Markdown source.
                padding = "\n" * text.count("\n", 0, block.start(1))
                exec(compile(padding + block[1], str(path), "exec"), values)
        finally:
            sys.modules["__main__"] = previous

        if figures and path in FIGURES:
            import holoviews as hv

            name, filename = FIGURES[path]
            hv.save(
                values[name], DOCS / "assets" / filename, backend="matplotlib", dpi=140
            )

    print(f"PASS {path.relative_to(ROOT)} ({len(blocks)} blocks)", flush=True)
    return len(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pages", nargs="*", type=Path, help="Paths relative to the repo or docs/"
    )
    parser.add_argument(
        "--figures", action="store_true", help="Refresh the sample plots"
    )
    args = parser.parse_args()

    pages = args.pages or [ROOT / "README.md", *sorted(DOCS.rglob("*.md"))]
    with tempfile.TemporaryDirectory(prefix="geosave-docs-") as directory:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(directory) / "matplotlib"))
        for page in pages:
            path = ROOT / page if (ROOT / page).is_file() else DOCS / page
            if not run_page(path.resolve(), directory, args.figures) and args.pages:
                parser.error(f"No executable Python blocks in {page}")


if __name__ == "__main__":
    main()
