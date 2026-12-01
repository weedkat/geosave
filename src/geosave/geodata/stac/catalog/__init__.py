"""STAC Items as a stac-geoparquet table: its layout, Collections and Items.

layout.py       columns, footer key, Arrow form
hrefs.py        absolute asset hrefs
collections.py  footer Collections; concat_catalogs
items.py        create_catalog, build_item

The accessors that use this layout (`rows.stac`, `row.stac`) and the rules
they require live in `core.vector`."""
