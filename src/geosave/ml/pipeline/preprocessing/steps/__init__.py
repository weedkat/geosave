"""Preprocessing steps, each from a one-level raster tree to a one-level raster tree.

A step is one of two kinds:

- a `LeafStep` runs one `Dataset.gs` method on each selected leaf and is
  named after it, keeping the method's arguments under the same names;
- a step across leaves, such as `Stack`, reads several leaves and writes one.

`nodes` selects the leaves a step reads; None selects every leaf. Each step
has its own module; `base` holds the two contracts."""
