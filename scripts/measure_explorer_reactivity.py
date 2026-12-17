"""Measure Explorer callbacks in a local Panel document without a browser.

Timings include Python rendering and Dask work, excluding fixture creation.
"""

import argparse
import json
from statistics import median
from time import perf_counter

from bokeh.document import Document
from dask.callbacks import Callback
from smoke_explorer import create_explorer


def measure(action, repeats):
    elapsed = []
    tasks = []
    for i in range(repeats):
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            start = perf_counter()
            action(i)
            elapsed.append((perf_counter() - start) * 1000)
    return {"median_ms": round(median(elapsed), 3), "total_tasks": len(tasks)}


def profile(viewer, repeats, cache_bytes):
    raster = viewer.layers[0]
    if cache_bytes is not None:
        raster.cache_bytes = cache_bytes
    fields = viewer.tables["Fields"]
    fields.selection = [0]
    vector = fields.footprints

    document = Document()
    start = perf_counter()
    document.add_root(viewer.page.view.get_root(document))
    construction_ms = (perf_counter() - start) * 1000

    ranges = viewer.map.ranges
    left, right = ranges.x_range
    bottom, top = ranges.y_range

    def pan(i):
        dx = (right - left) * (0.01 if i % 2 == 0 else 0)
        ranges.event(x_range=(left + dx, right + dx), y_range=(bottom, top))

    def zoom_round_trip(_):
        ranges.event(
            x_range=(left, (left + right) / 2), y_range=(bottom, (bottom + top) / 2)
        )
        ranges.event(x_range=(left, right), y_range=(bottom, top))

    def style_raster(i):
        raster.alpha = 0.4 if i % 2 == 0 else 0.8

    def style_vector(i):
        vector.color = "#112233" if i % 2 == 0 else "#334455"

    def select_layer(i):
        viewer.select_layer(vector if i % 2 == 0 else raster)

    operations = {}
    for action in (style_raster, style_vector, select_layer, pan, zoom_round_trip):
        operations[action.__name__] = measure(action, repeats)

    raster.visible = False
    operations["hidden_zoom_round_trip"] = measure(zoom_round_trip, repeats)
    return {
        "construction_ms": round(construction_ms, 3),
        "cache_bytes": raster.cache_bytes,
        "repeats": repeats,
        "operations": operations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cache-bytes", type=int, help="Raster pixel cache budget")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    viewer = create_explorer()
    try:
        print(json.dumps(profile(viewer, args.repeats, args.cache_bytes), indent=2))
    finally:
        viewer.close()
