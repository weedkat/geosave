# Documentation sample data and figures

## Sentinel-2 sample

[sample-scene.tif](sample-scene.tif) contains a small crop near Davis, California:

- Source Item: `S2C_10SEH_20250627_0_L2A`, acquired June 27, 2025.
- Catalog: [Element 84 Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2C_10SEH_20250627_0_L2A).
- Requested bounds: `(-121.82, 38.52, -121.79, 38.55)` in EPSG:4326.
- Output: EPSG:32610 at 10 metres, snapped to a 337 × 267 pixel grid.
- Bands: `red`, `green`, `blue`, `nir`, with reflectance scale `0.0001` and remaining offset `0`.
- Processing: read the selected bands onto the output grid and save as a COG.
- Radiometry: this Item declares `earthsearch:boa_offset_applied=true` while its
  asset metadata still declares offset `-0.1`. The COG conversion already
  applied that offset. The bundled TIFF records remaining offset `0` to avoid
  subtracting it twice; pixel values are unchanged. See the provider's
  [offset discussion](https://github.com/Element84/earth-search/issues/23) and
  [metadata issue](https://github.com/Element84/earth-search/issues/71).

Contains modified Copernicus Sentinel data (2025). See the
[Copernicus Sentinel data terms](https://dataspace.copernicus.eu/explore-data/data-collections/sentinel-data).
The bundled crop lets the first tutorial run without a live STAC service after
one small download. Its date and source are fixed; it is not current imagery.

`vegetation.jpg` is a natural-color rendering beside NDVI calculated from this
file. Color stretches are for display only.

## Training pair

[training-image.tif](training-image.tif) and
[training-labels.tif](training-labels.tif) are aligned 256 × 256 crops of
`dw_-100.2161543359_20.1295348778-20190130.tif` from the teaching dataset's
training split. Both use the first 256 rows and columns of the same tile.
The grid is EPSG:32614 at 10 metres.

- Imagery: B04/B03/B02/B08 renamed and ordered as `red`, `green`, `blue`, `nir`.
  Stored uint16 values retain scale `0.0001`, offset `0` and nodata `0`.
- Labels: expert reference classes from `classes.yaml`, stored as uint8,
  with class IDs 0–9 and nodata `255`. Class names and colors are embedded.
- Source snapshot: `fatmur/dynamicworld-300@5e65026ad47e1f02f9a48a3efee1028db3bb0d1a`.
- Source: Tait et al. (2021),
  [Dynamic World training dataset](https://doi.org/10.1594/PANGAEA.933475),
  [teaching subset](https://huggingface.co/datasets/fatmur/dynamicworld-300),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Contains modified Copernicus Sentinel data (2019). These are expert annotations,
not model predictions. The teaching subset remaps the source annotation class IDs
into its own zero-based class scheme.

## Figures

`home-preview.png` and `first-raster-ndvi.png` are saved from the GeoSave plot
objects in the landing page and quickstart. Reproduce them from a source checkout:

```bash
uv run python scripts/check_doc_examples.py --figures
```

`explorer-ndvi.png` shows the NDVI style controls in the
[explore guide](../guides/explore.md) with the basemap set to **None**.

`explorer-biomass.png`, `explorer-biomass-trend.png` and
`explorer-biomass-records.png` show the [map and analysis dialog](../guides/explore.md#biomass-over-time).
The selected Riverbend pass is at 07:45 UTC on 26 August.

## Notebook screenshots

The [quickstart](../examples/00_quickstart.md) uses two screenshots from the
saved run. `examples/tensorboard.png` shows run `0` with tags
filtered to `loss`. `examples/landcover.png` shows the first Item selected
in the published KHDTK catalog with the basemap set to **None**.
[Render the gallery](../contributing.md#render-the-gallery) to refresh the
other figures from the notebooks.
