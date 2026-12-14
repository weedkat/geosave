# Installation

GeoSave requires Python 3.12 or newer. Use a virtual environment and
choose **one** install below. In a notebook, select the same environment
as your kernel.

## From source (matches these docs)

These docs follow the repository’s `main` branch. The following commands
require Git. To reproduce a project, replace `main` with a commit SHA.

**Data and maps** — The base install includes raster and vector I/O,
STAC, spectral indices, plotting and interactive maps.

```bash
python -m pip install --upgrade "geosave @ git+https://github.com/weedkat/geosave.git@main"
```

**Models, training and prediction** — The `ml` extra includes the base
package plus PyTorch, Lightning and the model dependencies.

```bash
python -m pip install --upgrade "geosave[ml] @ git+https://github.com/weedkat/geosave.git@main"
```

**Working from a clone** — Use the [development install](#development-install)
to run the example notebooks and tests against your local source.

## Check the installation

Run this in the same shell or notebook that will run your code.

```python
import sys
from importlib.metadata import version

import geosave as gs

print(sys.executable)
print(version("geosave"), gs.__file__)
```

Check that the paths point to the environment and source you intended.
If a notebook cannot import GeoSave after installation, check the kernel
selection and restart it. For the `ml` install, also try
`from geosave.ml.torch import ModelChain`.

[Make your first map](quickstart.md){ .md-button .md-button--primary }
[Train on the sample pair](../guides/train.md#train-on-the-sample-pair){ .md-button }

## Extras

Use the extra name in brackets after `geosave`. Combine extras with commas,
for example `geosave[ml,cloud]`. The base package includes `geosave create`.
Running the generated workspace’s `main.py` needs `ml`.

| Extra | Use it for |
| --- | --- |
| `ml` | Models, training, prediction pipelines and `.gs.to_tensor()`. Includes TensorBoard and Hugging Face Hub. |
| `cloud` | [S3 and Google Cloud Storage](../guides/read-write.md#cloud-storage) via s3fs and gcsfs. |
| `mlflow` | The optional MLflow logger in the [training config](../guides/train.md#fit-and-test). |
| `all` | All of the above. |

## Development install

From the repository root, `uv sync` installs every extra and the development
tools, including the notebook kernel.

```bash
git clone https://github.com/weedkat/geosave.git
cd geosave
uv sync
uv run python scripts/check_doc_examples.py get-started/quickstart.md
```

The last command runs the first map in a temporary directory. For
[notebooks](../examples.md), select the checkout’s `.venv` kernel and
start in `examples/`. See [contributing](../contributing.md) for local
documentation and test commands.

## Release from PyPI

```bash
python -m pip install geosave
```

A release can lag `main`. Check the installed version before following
examples that use recently added methods.

## Test build from TestPyPI

[Development builds](https://test.pypi.org/project/geosave/) have a
`.dev` version. Replace `0.3.0.dev38` in **both** commands with the build
you want. Download the wheel separately so pip resolves its dependencies
from your normal index.

```bash
python -m pip download --no-deps --index-url https://test.pypi.org/simple/ --dest wheels "geosave==0.3.0.dev38"
python -m pip install --upgrade ./wheels/geosave-0.3.0.dev38-py3-none-any.whl
```

For extras, append the brackets to the wheel path.

```bash
python -m pip install --upgrade "./wheels/geosave-0.3.0.dev38-py3-none-any.whl[all]"
```
