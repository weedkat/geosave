"""Check the dependencies and entry points available to installed users."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

ROOT = Path(__file__).parents[1]


def test_all_extra_installs_every_other_extra():
    def requirements(*extras: str) -> bytes:
        return subprocess.check_output(
            [
                "uv",
                "export",
                "--locked",
                "--offline",
                "--no-cache",
                "--no-dev",
                "--no-emit-project",
                "--no-hashes",
                "--no-annotate",
                "--no-header",
                *extras,
            ],
            cwd=ROOT,
            timeout=30,
        )

    assert requirements("--extra", "all") == requirements(
        "--all-extras", "--no-extra", "all"
    )


@pytest.mark.slow
def test_base_wheel_opens_rasters_and_creates_a_workspace_without_torch(tmp_path):
    venv = tmp_path / "venv"
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(venv))
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)

    subprocess.run(
        [
            "uv",
            "sync",
            "--locked",
            "--offline",
            "--no-dev",
            "--no-editable",
            "--reinstall-package",
            "geosave",
            "--python",
            sys.executable,
        ],
        cwd=ROOT,
        env=env,
        check=True,
        timeout=120,
    )

    code = dedent("""
        import py_compile
        import sys
        from importlib.util import find_spec
        from pathlib import Path

        import geosave as gs
        import xarray as xr

        package = Path(gs.__file__).parent
        assert package.is_relative_to(sys.prefix)
        assert (package / "py.typed").is_file()
        assert find_spec("torch") is None

        with xr.open_dataset(sys.argv[1], engine="geosave") as scene:
            path = scene.gs.to_netcdf("scene.nc")

            with gs.open_raster(path) as loaded:
                xr.testing.assert_equal(loaded.red, scene.red)

        # Reproduce installers that precompile the workspace launcher.
        py_compile.compile(package / "cli/workspace/main.py", doraise=True)
    """)

    scene = ROOT / "docs/assets/sample-scene.tif"
    subprocess.run(
        [scripts / "python", "-I", "-c", code, scene],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=60,
    )

    subprocess.run(
        [scripts / "geosave", "create", "demo"],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=60,
    )

    workspace = tmp_path / "demo"
    for name in ("main.py", "README.md", ".gitignore", ".env.example"):
        assert (workspace / name).is_file()

    for name in ("configs", "data", "artifacts"):
        assert (workspace / name).is_dir()
