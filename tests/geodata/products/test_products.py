"""Products can be used independently of the model pipeline."""

import subprocess
import sys
from textwrap import dedent


def test_products_load_on_demand_without_ml():
    code = dedent("""
        import sys

        import geosave as gs

        assert "geosave.geodata.products" not in sys.modules
        assert "odc.stac" not in sys.modules

        optical = gs.products.Sentinel2L2A(bands=["B04"], provider=gs.products.Sentinel2Provider.element84)
        radar = gs.products.Sentinel1RTC(bands=["VV"])

        assert optical.collection == "sentinel-2-c1-l2a"
        assert radar.collection == "sentinel-1-rtc"
        assert "geosave.ml" not in sys.modules
        assert "torch" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
