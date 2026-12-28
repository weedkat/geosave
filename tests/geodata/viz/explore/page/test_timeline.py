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
        player.value = first.times[1]
        player.play()

        explorer.active_layer = second
        assert player.direction == 0
        assert player.value == dates[0]
        assert player.labels == ["2024-04-05T09:17:00.123", "2024-04-05T09:17:00.124"]
        second.name = "Green"
        assert player.label == "Green"
        player.value = dates[1]

        explorer.active_layer = first
        assert player.value == first.time == first.times[1]
        first.time = first.times[2]
        assert player.value == first.times[2]
        assert second.time == dates[1]
    finally:
        timeline.release()
        explorer.close()


def test_play_from_the_last_date_restarts_the_active_raster(monthly):
    viewer = monthly.gs.explore("B04")
    try:
        layer = viewer.active_raster
        player = viewer.page.timeline.player
        layer.time = layer.times[-1]
        assert player.visible_buttons == ["previous", "play", "next"]

        player.play()

        assert player.value == layer.time == layer.times[0]
        assert player.direction == 1
        assert player.visible_buttons == ["previous", "pause", "next"]

        player.pause()
        assert player.visible_buttons == ["previous", "play", "next"]
    finally:
        viewer.close()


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


def test_player_tracks_visibility_and_duplicate_layer_names(monthly):
    first, second, third = [RasterLayer(monthly, "B04") for _ in range(3)]
    explorer = Explorer(layers=[first, second, third])
    timeline = Timeline(explorer)
    player = timeline.player
    try:
        explorer.active_layer = second
        assert player.label == "B04 (2)"
        player.value = second.times[1]
        assert second.time == second.times[1]
        assert first.time == first.times[0]

        explorer.active_layer = third
        assert player.label == "B04 (3)"
        first.name = "Red"
        assert player.label == "B04 (2)"
        explorer.remove(second)
        assert player.label == "B04"

        player.play()
        third.visible = False
        assert not player.visible
        assert player.direction == 0
        third.visible = True
        assert player.visible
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


def test_dragging_the_timeline_only_loads_the_committed_date(monthly):
    viewer = monthly.gs.explore("B04")
    try:
        layer = viewer.active_raster
        player = viewer.page.timeline.player
        selected = []
        layer.param.watch(lambda event: selected.append(event.new), "time")

        player._process_events({"value": 1})
        player._process_events({"value": 2})
        assert selected == []

        player._process_events({"value_throttled": 2})
        assert selected == [layer.times[2]]
    finally:
        viewer.close()
