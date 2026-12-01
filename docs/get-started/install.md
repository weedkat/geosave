# Installation

GeoSave needs Python 3.12 or newer. Install it into your project's virtual
environment; in a notebook, select that environment as the kernel.

## From source (matches these docs)

These docs follow the repository's `main` branch. Installing from it needs Git:

```bash
python -m pip install --upgrade "geosave @ git+https://github.com/weedkat/geosave.git@main"
```

With models and training:

```bash
python -m pip install --upgrade "geosave[ml] @ git+https://github.com/weedkat/geosave.git@main"
```

To reproduce a project, replace `main` with a commit SHA.

## Test build from TestPyPI

Every push to `main` publishes a development build to
[TestPyPI](https://test.pypi.org/project/geosave/). Download the wheel from
TestPyPI, then install its dependencies from your normal index:

```bash
python -m pip download --no-deps --index-url https://test.pypi.org/simple/ --dest wheels "geosave==0.3.0.dev38"
python -m pip install --upgrade ./wheels/geosave-0.3.0.dev38-py3-none-any.whl
```

Replace `0.3.0.dev38` in **both** commands with the build you want from the
TestPyPI page. Downloading separately keeps TestPyPI's unrelated test packages
out of dependency resolution. Add extras to the wheel path:

```bash
python -m pip install --upgrade "./wheels/geosave-0.3.0.dev38-py3-none-any.whl[all]"
```

## Release from PyPI

```bash
python -m pip install geosave
```

A release can lag `main`; check its version against the page you follow.

## Extras

The base package opens, explores, searches, loads and writes geospatial data,
and provides the `geosave` CLI. Extras add the rest:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `ml` | torch, Lightning, timm, TerraTorch, Kornia, torchmetrics, Hugging Face Hub | models, training, pipelines, `.gs.to_tensor()` |
| `cloud` | s3fs, gcsfs | `s3://` and `gs://` paths |
| `mlflow` | MLflow | the MLflow logger, added when `MLFLOW_TRACKING_URI` is set |
| `flows` | `ml` + Prefect | experimental workflow deployment |
| `all` | every extra above | the example notebooks |

A feature whose extra is missing fails with `ModuleNotFoundError` naming the
package. `import geosave` never imports torch.

## Development install

From a clone of the repository:

```bash
uv sync                 # every extra and the development tools
uv run pytest           # tests
uv run zensical serve   # these docs, locally
```

## Check the installation

```bash
python -c "from importlib.metadata import version; print(version('geosave'))"
```

Then follow the [quickstart](quickstart.md).
