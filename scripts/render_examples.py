"""Render saved notebook cells for Zensical without starting a kernel."""

import base64
import json
import re
import shutil
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = DOCS / "examples"
REPO = "https://github.com/weedkat/geosave"
FIGURES = {
    "00_quickstart": {
        "original-pair": "Sentinel-2 image alongside the original annotations",
        "36b980e0": "Sentinel-2 image alongside the remapped training classes",
        "metric-plots": "Training and validation loss by step",
        "validation-iou": "Training and validation pixel accuracy by step",
        "2e9213ec": "Held-out Sentinel-2 tile and predicted land cover",
    },
    "01_rasters": {
        "view": "Sentinel-2 image in natural colour",
        "map": "Vegetation index across the tile",
        "labels": "Land-cover annotations",
        "tree-ndvi": "Vegetation index for tree pixels",
        "rasterize": "Mean vegetation index by patch",
    },
    "02_sources": {
        "tile": "Sentinel-2 view of Menteng",
        "monthly": "August optical composite over central Jakarta",
        "subset": "Radar backscatter from the saved cube",
    },
    "05_training": {
        "predict": "Reference and predicted classes on a synthetic RGB sample"
    },
}

SCREENSHOTS = {
    ("00_quickstart", "adc7e822"): (
        "tensorboard.png",
        "TensorBoard showing training loss by epoch and step alongside validation loss",
    ),
    ("00_quickstart", "9ed1edc4"): (
        "landcover.png",
        "Explorer showing a land-cover prediction from the KHDTK catalog",
    ),
}


def render_outputs(cell: dict, notebook: str):
    """Keep static displays. Never embed notebook scripts, widgets or iframes."""
    screenshot = SCREENSHOTS.get((notebook, cell["id"]))
    if screenshot:
        filename, description = screenshot
        image = Path("assets/examples") / filename
        if not (DOCS / image).is_file():
            raise FileNotFoundError(image)
        yield f"![{description}](../{image})"
        if filename == "landcover.png":
            yield "Yellow marks class 5 (shrub and scrub) in this saved run. White gaps inside the raster are nodata."
        return

    figure = 0
    for output in cell["outputs"]:
        data = output.get("data", {})
        html = "".join(data.get("text/html", ""))
        # HoloViews can save a Matplotlib figure inside an HTML image tag.
        embedded = re.match(
            r"""<img src=['"]data:image/png;base64,([A-Za-z0-9+/=]+)""", html
        )
        png = embedded[1] if embedded else "".join(data.get("image/png", ""))
        if png:
            suffix = f"-{figure}" if figure else ""
            name = f"{notebook}-{cell['id']}{suffix}.png"
            figure += 1
            (PAGES / name).write_bytes(base64.b64decode(png, validate=True))
            description = FIGURES.get(notebook, {}).get(
                cell["id"], f"Figure {figure} from {notebook}"
            )
            yield f"![{description}]({name})"
            continue

        if 'class="dataframe"' in html:
            # Preserve grouped headers and row spans without embedding notebook CSS.
            table = ElementTree.fromstring(
                html[html.index("<table") : html.index("</table>") + 8]
            )
            for element in table.iter():
                if element.tag not in {"table", "thead", "tbody", "tr", "th", "td"}:
                    raise ValueError(f"Unexpected tag in {cell['id']}: {element.tag}")
                element.attrib = {
                    key: value
                    for key, value in element.attrib.items()
                    if key in {"rowspan", "colspan"}
                }
            yield ElementTree.tostring(table, encoding="unicode", method="html")
            continue

        if "application/vnd.jupyter.widget-view+json" in data:
            if ".explore(" in "".join(cell["source"]):
                yield "*Open this cell in Jupyter to interact with the map.*"
            continue

        text = "".join(data.get("text/plain", ""))
        if output.get("name") == "stdout":
            text = "".join(output["text"])
        text = re.sub(r"\x1b\[[0-9;]*m", "", text).strip()
        if text and not text.startswith(("<Axes:", "/home/", "[####")):
            text = "\n".join(line.rstrip() for line in text.splitlines())
            yield f"```text\n{text}\n```"


def render_notebook(path: Path) -> None:
    cells = json.loads(path.read_text())["cells"]
    parts = []
    for cell in cells:
        source = "".join(cell["source"]).strip()
        if cell["cell_type"] == "markdown":
            source = re.sub(r"\]\((\d\d_\w+)\.ipynb", r"](\1.md", source)
            source = source.replace("](../docs/", "](../")
            source = source.replace("](configs/", "](")
            source = source.replace(
                "](README.md", f"]({REPO}/blob/main/examples/README.md"
            )
            parts.append(source)
        elif cell["cell_type"] == "code":
            parts.append(f"```python\n{source}\n```")
            parts.extend(render_outputs(cell, path.stem))

    title, intro = parts[0].split("\n", 1)
    links = (
        f"[View on GitHub]({REPO}/blob/main/examples/{path.name}) · "
        f"[Download notebook]({REPO}/raw/main/examples/{path.name})"
    )
    if not any(cell.get("outputs") for cell in cells):
        links += "\n\n*This notebook has no saved outputs. The code is shown in full.*"
    parts[:1] = [title, links, intro.strip()]
    (PAGES / f"{path.stem}.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    PAGES.mkdir(exist_ok=True)
    for config in (ROOT / "examples/configs").glob("*.yaml"):
        shutil.copyfile(config, PAGES / config.name)

    for path in sorted((ROOT / "examples").glob("[0-9][0-9]_*.ipynb")):
        render_notebook(path)
