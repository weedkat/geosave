import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from geosave.errors import RasterValidationError
from geosave.ml import (
    AlignGrid,
    Composite,
    FillMissing,
    MaskAndScale,
    Normalize,
    RasterPreprocessor,
    SelectBands,
    Stack,
)
from tests.geodata.conftest import _refuse
from tests.geodata.raster.sampling.conftest import build_scene


def test_outputs_route_lazy_rasters_in_declared_order_without_changing_bands():
    optical = build_scene().chunk()
    radar = optical.red.rename("VV")
    sources = {"s2": optical, "qa": optical.red > 0, "s1": radar}
    recipe = RasterPreprocessor(outputs={"s1": "radar", "s2": "image"})

    with dask.config.set(scheduler=_refuse):
        prepared = recipe(sources)

    assert recipe.in_keys == ["s1", "s2"]
    assert recipe.out_keys == ["radar", "image"]
    assert list(prepared) == ["radar", "image"]
    assert prepared["image"] is optical
    assert prepared["radar"] is radar
    assert prepared["radar"].name == "VV"
    assert recipe(sources, return_all=True)["qa"] is sources["qa"]
    assert list(sources) == ["s2", "qa", "s1"]


def test_outputs_cannot_overwrite_another_model_input():
    with pytest.raises(ValueError, match="unique"):
        RasterPreprocessor(outputs={"s1": "image", "s2": "image"})


def test_targeted_steps_preserve_an_independently_prepared_input():
    source = build_scene().rename(red="B04", nir="B08")
    radar = build_scene().rename(red="VV", nir="VH")
    raw = {"s1": radar, "s2": source.assign(SCL=source.B04.astype("uint8"))}

    with dask.config.set(scheduler=_refuse):
        data = RasterPreprocessor(
            [
                SelectBands(["B08", "B04"], targets=["s2"]),
                MaskAndScale(targets=["s2"]),
                AlignGrid(reference="s2", targets=["s1"]),
                Stack(output="s2", inputs=["s2"], dtype="float32"),
                Normalize([0.0, 0.0], [1.0, 1.0], targets=["s1"]),
                Stack(output="image", inputs=["s2", "s1"]),
                Stack(output="radar", inputs=["s1"]),
            ]
        )(raw)

    image = data["image"]
    assert set(data) == {"s1", "s2", "image", "radar"}
    assert data["s2"].band.values.tolist() == ["B08", "B04"]
    assert data["radar"].band.values.tolist() == ["VV", "VH"]
    assert image.dims == ("time", "band", "y", "x")
    assert image.band.values.tolist() == ["B08", "B04", "VV", "VH"]
    assert list(raw["s2"].data_vars) == ["B04", "B08", "SCL"]
    with pytest.raises(TypeError, match="Normalize.*image.*Dataset.*DataArray"):
        Normalize([0.0], [1.0], targets=["image"])(data)


def test_a_composite_keeps_only_the_bins_every_source_acquired():
    s2 = build_scene(times=pd.to_datetime(["2025-01-02", "2025-02-02", "2025-03-02"]))
    s1 = build_scene(times=pd.to_datetime(["2025-02-08", "2025-04-09"])).rename(
        red="VV", nir="VH"
    )
    dem = build_scene(times=None).red

    with dask.config.set(scheduler=_refuse):
        monthly = Composite("MS", "median", targets=["s2", "s1", "dem"])(
            {"s2": s2, "s1": s1, "dem": dem}
        )
        assert monthly["dem"] is dem

        stacked = Stack(output="image", inputs=["s2", "s1"])(monthly)

    assert stacked["s2"] is monthly["s2"]
    assert stacked["s1"] is monthly["s1"]
    assert stacked["dem"] is dem

    image = stacked["image"]
    assert image.time.dt.month.values.tolist() == [2]
    np.testing.assert_array_equal(image.sel(band="VV"), monthly["s1"].VV)


def test_interpolation_keeps_the_bins_it_fills():
    s2 = build_scene(times=pd.to_datetime(["2025-01-02", "2025-03-02"]))

    monthly = Composite("MS", "mean", interpolation="linear", targets=["s2"])(
        {"s2": s2}
    )["s2"]

    assert monthly.time.dt.month.values.tolist() == [1, 2, 3]
    assert not monthly.red.sel(time="2025-02").isnull().any()


def test_single_band_and_array_selection_are_explicit():
    source = build_scene()
    one = Stack(output="height", inputs=["dem"])({"dem": source.red})["height"]
    assert one.band.values.tolist() == ["red"]

    selected = SelectBands(["nir"], targets=["image"])({"image": source.gs.to_array()})
    assert selected["image"].band.values.tolist() == ["nir"]


def test_band_selection_can_keep_the_source_for_another_model_input():
    scene = build_scene().gs.to_array()
    data = {"scene": scene}
    recipe = RasterPreprocessor(
        [
            SelectBands(["nir"], targets=["scene"], output="infrared"),
            SelectBands(["red"], targets=["scene"]),
        ]
    )

    with dask.config.set(scheduler=_refuse):
        prepared = recipe(data)

    assert list(data) == ["scene"]
    assert scene.band.values.tolist() == ["red", "nir"]
    xr.testing.assert_identical(prepared["scene"], scene.sel(band=["red"]))
    xr.testing.assert_identical(prepared["infrared"], scene.sel(band=["nir"]))


def test_a_named_raster_step_output_needs_one_target_and_a_free_key():
    with pytest.raises(ValueError, match="one target"):
        SelectBands(["red"], targets=["a", "b"], output="image")

    scene = build_scene()
    with pytest.raises(ValueError, match="image.*already exists"):
        MaskAndScale(targets=["a"], output="image")({"a": scene, "image": scene.red})


def test_temporal_grouping_keeps_only_the_months_observed_by_all_model_inputs():
    from geosave import iter_temporal

    optical = build_scene(times=pd.to_datetime(["2025-01-03", "2025-03-04"]))
    radar = build_scene(
        times=pd.to_datetime(["2025-01-10", "2025-02-12", "2025-03-14"])
    ).rename(red="VV", nir="VH")

    monthly = Composite("MS", "mean", targets=["s2", "s1"])(
        {"s2": optical, "s1": radar}
    )
    image = Stack(output="image", inputs=["s2", "s1"])(monthly)

    assert [
        int(group["image"].time.dt.month.item()) for group in iter_temporal(image, "MS")
    ] == [1, 3]

    # February, which the optical source missed, is a gap between labels.
    with pytest.raises(ValueError, match=r"incomplete MS buckets \['2025-02-01'\]"):
        list(iter_temporal(image, "MS", size=2, missing="raise"))

    dem = build_scene(times=None).red
    cloud = optical.red > 0
    with dask.config.set(scheduler=_refuse):
        empty = Composite("MS", "mean", targets=["s2", "s1", "dem"])(
            {
                "s2": optical,
                "s1": radar.isel(time=[]),
                "dem": dem,
                "cloud": cloud,
            }
        )

    assert empty["s2"].sizes["time"] == empty["s1"].sizes["time"] == 0
    assert empty["dem"] is dem
    assert empty["cloud"] is cloud
    assert list(iter_temporal(empty, "MS")) == []


def test_stack_roundtrips_per_band_metadata_in_the_selected_order():
    source = build_scene().isel(time=0)
    source.red.attrs.update(units="1", wavelength=665)
    source.nir.attrs["units"] = "m"

    image = Stack(output="image", inputs=["optical"])({"optical": source})["image"]
    with dask.config.set(scheduler=_refuse):
        selected = image.sel(band=["nir", "red"])
        reordered = Stack(output="input", inputs=["image"])({"image": selected})[
            "input"
        ]
        bands = reordered.gs.to_dataset()

    assert list(bands.data_vars) == ["nir", "red"]
    assert bands.red.attrs["units"] == "1"
    assert bands.red.attrs["wavelength"] == 665
    assert bands.nir.attrs["units"] == "m"
    assert "wavelength" not in bands.nir.attrs
    assert reordered.raster.values.tolist() == ["optical", "optical"]


def test_stack_refuses_conflicting_band_labels_and_dates_before_reading():
    source = build_scene().isel(time=0)
    other = build_scene().isel(time=1)

    with dask.config.set(scheduler=_refuse):
        with pytest.raises(ValueError, match="time"):
            Stack(output="image", inputs=["a", "b"])({"a": source.red, "b": other.nir})

        source.red.attrs["band"] = "1"
        with pytest.raises(ValueError, match="attribute 'band'.*coordinate"):
            Stack(output="image", inputs=["optical"])({"optical": source})


def test_stack_preserves_decoded_zero_in_either_channel_order(tmp_path):
    import geosave as gs

    stored = build_scene().isel(time=0).astype("uint16")
    stored.red.attrs.update(scale_factor=0.01, _FillValue=0)
    stored.nir.attrs.update(scale_factor=0.02, _FillValue=65535)
    decoded = stored.gs.mask_and_scale().assign_attrs(title="optical", _FillValue=0)
    stack = Stack(output="image", inputs=["optical"])

    for order in (["red", "nir"], ["nir", "red"]):
        with dask.config.set(scheduler=_refuse):
            image = stack({"optical": decoded[order]})["image"]

        assert image.attrs == {"title": "optical"}
        path = image.gs.to_netcdf(tmp_path / f"{order[0]}.nc")

        with gs.open_raster(path, mask_and_scale=True) as reopened:
            for name in order:
                np.testing.assert_allclose(reopened.image.sel(band=name), decoded[name])


def test_composite_end_origin_keeps_native_edge_defaults():
    import xarray as xr

    dates = pd.date_range("2025-01-01T06:00", periods=5, freq="19h")
    source = build_scene(times=dates)

    actual = Composite("17h", "mean", origin="end", targets=["image"])(
        {"image": source}
    )["image"]

    # Bins without an acquisition are left out; the others are the native composite.
    expected = source.gs.composite("17h", "mean", origin="end").dropna(
        "time", how="all"
    )
    xr.testing.assert_identical(actual, expected)


def test_geographic_xy_grid_works_through_chips():
    from affine import Affine
    from odc.geo.geobox import GeoBox

    from geosave import RasterChipper

    grid = GeoBox((10, 12), Affine(0.01, 0, 10, 0, -0.01, 50), "EPSG:4326")
    raw = build_scene(grid, times=pd.date_range("2025-01-01", periods=3))
    prepared = Stack(output="image", inputs=["source"])({"source": raw})

    chip = RasterChipper(prepared, size=8)[0]
    assert chip["image"].gs.to_tensor().shape == (3, 2, 8, 8)


def test_align_grid_reprojects_only_the_target_before_stacking():
    from tests.geodata.raster.sampling.conftest import GRID

    fine = build_scene(GRID, times=None)
    coarse = build_scene(GRID.zoom_out(2), times=None).red.rename("VV")
    with dask.config.set(scheduler=_refuse):
        aligned = AlignGrid("s2", targets=["s1"])({"s1": coarse, "s2": fine})
        image = Stack(output="image", inputs=["s2", "s1"])(aligned)["image"]

    assert aligned["s2"] is fine
    assert image.gs.geobox == fine.gs.geobox
    assert image.band.values.tolist() == ["red", "nir", "VV"]
    assert image.sel(band="VV").notnull().any().compute().item()


def test_stack_preserves_flag_meaning_for_subsequent_resampling():
    raw = build_scene().isel(time=slice(2))
    landcover = (raw.red >= 100).astype("float32") * 2
    landcover = landcover.rename("class_id").gs.write_flags({0: "water", 2: "land"})
    classes = Stack(output="classes", inputs=["cover"])({"cover": landcover})["classes"]

    assert classes.gs.flags == landcover.gs.flags

    mixed = Stack(output="image", inputs=["cover", "reflectance"])(
        {"cover": landcover, "reflectance": raw.nir}
    )

    with pytest.raises(RasterValidationError, match="class IDs"):
        Composite("MS", "mean", interpolation="nearest", targets=["image"])(mixed)

    channels = mixed["image"].rename(band="channel")
    with pytest.raises(RasterValidationError, match="class IDs"):
        channels.gs.composite("MS", "mean")

    selected = mixed["image"].sel(band="class_id")
    with pytest.raises(RasterValidationError, match="class IDs"):
        selected.gs.composite("MS", "mean")

    assert selected.gs.flags == landcover.gs.flags
    assert selected.gs.write_flags(None).gs.flags is None
    assert not selected.gs.colorize().gs.is_categorical

    nir = mixed["image"].sel(band="nir")
    np.testing.assert_array_equal(
        nir.gs.composite("MS", "mean"), raw.nir.gs.composite("MS", "mean")
    )


def test_casting_selected_channels_preserves_each_source_and_legend():
    scene = build_scene()
    cover = (scene.red > 0).astype("float32").rename("cover")
    cover = cover.gs.write_flags({0: "water", 1: "land"})
    image = Stack(output="image", inputs=["labels", "optical"])(
        {"labels": cover, "optical": scene.nir}
    )["image"]
    assert isinstance(image, xr.DataArray)

    channels = {name: image.sel(band=name).rename(name) for name in ("cover", "nir")}
    stack = Stack(output="input", inputs=["nir", "cover"], dtype="float32")

    with dask.config.set(scheduler=_refuse):
        restored = stack(channels)["input"].gs.to_dataset()

    assert restored.cover.attrs["raster"] == "labels"
    assert restored.nir.attrs["raster"] == "optical"
    assert restored.cover.gs.flags == cover.gs.flags
    assert restored.nir.gs.flags is None


def test_mixed_channels_keep_their_class_ids_across_cast_and_date_concat(tmp_path):
    import geosave as gs

    source = build_scene().isel(time=slice(2))
    codes = (source.red % 2 * 2049).astype("uint16").rename("class_id")
    class_map = {0: "water", 2049: "trees"}
    stack = Stack(output="image", inputs=["cover", "reflectance"], dtype="float32")

    observations = {}
    for index in range(2):
        cover = codes.isel(time=index).gs.write_flags(class_map)
        nir = source.nir.isel(time=index)

        image = stack({"cover": cover, "reflectance": nir})["image"]
        observations[str(index)] = image.to_dataset()

    with dask.config.set(scheduler=_refuse):
        tree = xr.DataTree.from_dict(observations)
        combined = tree.gs.concat("time").gs.to_dataset()
        bands = combined.image.gs.to_dataset()

    assert bands.class_id.gs.flags.class_map == class_map
    assert bands.nir.gs.flags is None
    np.testing.assert_array_equal(bands.class_id, codes)

    path = combined.image.gs.to_netcdf(tmp_path / "classes.nc", dim="band")
    with gs.open_raster(path) as restored:
        assert restored.class_id.gs.flags.class_map == class_map
        assert restored.nir.gs.flags is None

    tree["1"] = observations["1"].assign_coords(
        flag_meanings=("band", ["water roofs", None])
    )
    with pytest.raises(RasterValidationError, match="flag_meanings"):
        tree.gs.concat("time")

    renamed = {
        date: child.to_dataset().rename(band="channel")
        for date, child in tree.children.items()
    }
    with pytest.raises(RasterValidationError, match="flag_meanings"):
        xr.DataTree.from_dict(renamed).gs.concat("time")

    narrow = Stack(output="image", inputs=["cover"], dtype="float16")
    with pytest.raises(ValueError, match="float16"):
        narrow({"cover": codes.gs.write_flags(class_map)})


def test_single_source_defaults_only_transform_image():
    scene = build_scene()
    auxiliary = scene.red
    recipe = RasterPreprocessor(
        [
            SelectBands(["nir", "red"]),
            MaskAndScale(),
            Normalize(mean=[0, 0], std=[1, 1]),
            FillMissing(0),
            Stack(),
        ]
    )

    with dask.config.set(scheduler=_refuse):
        prepared = recipe({"image": scene, "aux": auxiliary})

    assert prepared["image"].band.values.tolist() == ["nir", "red"]
    assert prepared["aux"] is auxiliary
