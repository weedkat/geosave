# Testing GeoSave

Start with a caller and a small input whose result you can work out by hand.
For example, give `fields.gs.zonal_stats` two fields with distinct values and
join the result back to the fields. This checks that each total reaches the
right feature even if the implementation changes how it groups the pixels.

Tests follow the source tree. Look for an existing workflow to extend first.

| Area | What a caller depends on |
| --- | --- |
| `geodata/io`, `geodata/raster`, `geodata/vector` | Files reopen with their values, grids, observation times and metadata. Lazy reads wait until the caller requests pixels. |
| `geodata/stac` | Published items can be found and loaded with their assets and collection metadata. |
| `geodata/viz` | Drawn pixels, footprints and time series follow the current view and selection. |
| `ml`, `cli` | Training produces a release that can reopen and predict on another scene. |

Use independent expected values. When the contract concerns I/O, observe the
files or reads directly. Keep import checks for dependency boundaries. Avoid
pinning helper calls, complete lists of available models or incidental wording.

Run `uv run pytest` for the default suite. Select local slow workflows with
`uv run pytest -m slow`. Integration tests use external services and may write
remote data.
