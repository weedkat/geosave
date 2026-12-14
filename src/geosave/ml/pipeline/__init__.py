"""The pipeline and one package per stage; the public names are declared in `geosave.ml`.

- `ingestion`: one ingestor coordinating the named raster inputs
- `preprocessing`: the preprocessor and its steps
- `prediction`: the predictor contract; `prediction/torch/`: the PyTorch predictors
- `publishing`: one publisher per product format

`typing` holds `PipelineData`, the value every stage takes and returns.
"""
