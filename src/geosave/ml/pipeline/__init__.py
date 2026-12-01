"""The pipeline and one package per stage; the public names are declared in `geosave.ml`.

- `ingestion`: one raster ingestor per source collection
- `preprocessing`: the preprocessor and its steps, from a raster tree to temporal samples
- `prediction`: the predictor contract
- `postprocessing`: one postprocessor per task
- `publishing`: one publisher per product format

`typing` holds the values the stages hand each other.
"""
