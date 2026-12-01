"""Package dependency direction and import cost."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src"


def _run(code: str) -> str:
    """Return the last line a fresh interpreter prints for `code`."""
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return result.stdout.strip().splitlines()[-1]


def _loads(imports: str, module: str) -> bool:
    """Report whether importing `imports` also loads `module`."""
    return (
        _run(f"import sys\nimport {imports}\nprint({module!r} in sys.modules)")
        == "True"
    )


@pytest.mark.slow
def test_geodata_loads_no_torch():
    assert not _loads(
        "geosave.geodata, geosave.geodata.io",
        "torch",
    )


@pytest.mark.slow
def test_the_model_loads_no_lightning():
    loaded = _run(
        """
import sys
from geosave.ml.torch import ModelChain

ModelChain.from_config({
    "head": {"name": "segmentation", "init_args": {"feature_channels": 4, "num_classes": 2}},
})
print("lightning" in sys.modules)
"""
    )
    assert loaded == "False"


def test_the_pipeline_package_imports_no_ml_framework():
    # Importing `geosave.ml` loads torch through huggingface_hub's ModelHubMixin
    # when torch is installed; the rule is that pipeline modules never import a
    # framework, anywhere in a module, except inside a `<framework>/` subpackage,
    # such as `prediction/torch/`, which imports its own framework.
    frameworks = ("torch", "lightning", "tensorflow", "jax")
    imports = []
    for path in sorted((SRC / "geosave" / "ml" / "pipeline").rglob("*.py")):
        if set(path.parts) & set(frameworks):
            continue

        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append((path.name, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imports.append((path.name, node.module))

    framework_imports = []
    for name, module in imports:
        if module.split(".")[0] in frameworks or module.startswith("geosave.ml.torch"):
            framework_imports.append((name, module))

    assert framework_imports == []


@pytest.mark.slow
def test_library_loads_no_flows_or_prefect():
    imports = "geosave, geosave.ml, geosave.cli.main"
    loaded = _run(
        f"import sys\nimport {imports}\n"
        "print([m for m in ('geosave_flows', 'prefect') if m in sys.modules])"
    )
    assert loaded == "[]"


def test_the_model_imports_no_training_code():
    # The model is released and run without its training: `ml.torch.model`
    # reads only itself and the tensor types of `ml.torch.typing`.
    allowed = ("geosave.ml.torch.model", "geosave.ml.torch.typing")
    imports = []
    for path in sorted((SRC / "geosave" / "ml" / "torch" / "model").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imports.append((path.name, node.module))

    training_imports = []
    for name, module in imports:
        if module.startswith("geosave.ml.torch") and not module.startswith(allowed):
            training_imports.append((name, module))

    assert training_imports == []


@pytest.mark.slow
def test_the_model_package_loads_no_lightning():
    assert not _loads(
        "geosave.ml.torch.model.chain, geosave.ml.torch.model.modules", "lightning"
    )
