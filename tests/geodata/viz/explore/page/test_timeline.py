import gc
import weakref

import numpy as np

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.raster import RasterLayer
from geosave.geodata.viz.explore.layers.vector import VectorLayer
from geosave.geodata.viz.explore.page.timeline import Timeline


def test_switching_rasters_pauses_and_restores_each_acquisition(monthly):
    first = RasterLayer(monthly, "B04")
    dates = np.array(
        ["2024-04-05T09:17:00.123", "2024-04-05T09:17:00.124"], dtype="datetime64[ns]"
    )
    second = RasterLayer(monthly.isel(time=[0, 1]).assign_coords(time=dates), "B03")
    explorer = Explorer(layers=[first, second])
    timeline = Timeline(explorer)
    player = timeline.player
    try:
        player.get_root()
        assert player.visible
        assert player.labels == ["2024-03-05", "2024-04-05", "2024-05-05"]
        player.value = first.times[2]
        player.play()

        explorer.active_layer = second
        assert player.direction == 0
        assert player.value == dates[0]
        assert player.labels == ["2024-04-05T09:17:00.123", "2024-04-05T09:17:00.124"]
        second.name = "Green"
        assert player.label == "Green"
        player.value = dates[1]

        explorer.active_layer = first
        assert player.value == first.time == first.times[2]
        first.time = first.times[1]
        assert player.value == first.times[1]
        assert second.time == dates[1]
    finally:
        timeline.release()
        explorer.close()


def test_player_is_hidden_without_multiple_acquisitions(monthly, scene, fields):
    vector = VectorLayer(fields)
    timeless = RasterLayer(scene)
    single = RasterLayer(monthly.isel(time=[0]))
    dated = RasterLayer(monthly)
    explorer = Explorer(layers=[vector, timeless, single, dated])
    timeline = Timeline(explorer)
    player = timeline.player
    try:
        assert not player.visible
        for layer in (timeless, single, vector):
            explorer.active_layer = dated
            assert player.visible
            player.play()
            explorer.active_layer = layer
            assert not player.visible
            assert player.direction == 0
    finally:
        timeline.release()
        explorer.close()


def test_player_tracks_the_active_side_of_a_pinned_pair(monthly):
    first, second, third = [RasterLayer(monthly, "B04") for _ in range(3)]
    explorer = Explorer(layers=[first, second, third])
    timeline = Timeline(explorer)
    player = timeline.player
    try:
        explorer.compare_with(second)
        explorer.active_layer = second
        assert player.label == "B04 (2)"
        player.value = second.times[1]
        assert second.time == second.times[1]
        assert first.time == first.times[0]

        explorer.active_layer = third
        assert not player.visible
        first.visible = False
        assert explorer.comparison.pair is None
        assert player.visible
        assert player.label == "B04 (3)"

        explorer.compare_with(second)
        explorer.remove(second)
        assert explorer.comparison.pair is None
        assert player.visible
        assert player.label == "B04 (2)"

        player.play()
        third.visible = False
        assert not player.visible
        assert player.direction == 0
    finally:
        timeline.release()
        explorer.close()


def test_removed_layers_and_released_player_are_detached(monthly):
    first = RasterLayer(monthly, "B04")
    second = RasterLayer(monthly, "B03")
    explorer = Explorer(layers=[first, second])
    timeline = Timeline(explorer)
    player = timeline.player
    removed = weakref.ref(first)
    explorer.remove(first)
    del first
    gc.collect()
    assert removed() is None

    timeline.release()
    player.value = second.times[1]
    assert second.time == second.times[0]
    second.time = second.times[2]
    assert player.value == second.times[1]
    explorer.close()
