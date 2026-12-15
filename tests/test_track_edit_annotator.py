"""Tests for the TrackEditAnnotator widget, driven by real funtracks edits."""

import numpy as np
import pytest

pytest.importorskip("napari_track_edit")

from funtracks.user_actions import UserDeleteEdge  # noqa: E402
from napari_track_edit._nte_app import NTEApp  # noqa: E402
from napari_track_edit.data_views import TracksViewer  # noqa: E402

from tracktour._napari.track_annotator.samplers import (  # noqa: E402
    DUCBEdgeSampler,
    RandomEdgeSampler,
    TrajectoryEdgeSampler,
)
from tracktour._napari.track_annotator.track_edit_annotator import (  # noqa: E402
    EDGE_VECTOR_NAME,
    TrackEditAnnotator,
)


@pytest.fixture(autouse=True)
def reset_singletons():
    """TracksViewer and NTEApp are per-process singletons; don't leak them."""
    for cls in (NTEApp, TracksViewer):
        if hasattr(cls, "_instance"):
            del cls._instance
    yield
    if hasattr(TracksViewer, "_instance"):
        instance = TracksViewer._instance
        if getattr(instance, "viewer", None) is not None:
            instance.viewer.keymap.clear()
    for cls in (NTEApp, TracksViewer):
        if hasattr(cls, "_instance"):
            del cls._instance


@pytest.fixture
def tracks(synthetic_tracked):
    """Three chains over 3 frames (funtracks ids): 1-4-7, 2-5-8, 3-6-9."""
    return synthetic_tracked.as_funtracks()


@pytest.fixture
def annotator(make_napari_viewer, tracks):
    """An annotator with tracks loaded in track-edit, but no sampler applied."""
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    annotator = TrackEditAnnotator(viewer)
    tracks_viewer.tracks_list.add_tracks(tracks, "test")
    return annotator


def apply_random(annotator):
    annotator._sampler_type_combo.value = "Random"
    annotator._apply_sampler()


def presented(annotator):
    return annotator._edge_sampler.current()


def press_next(annotator):
    """Press Next, return the edge now on display (None if annotating finished)."""
    annotator._display_next_edge()
    if EDGE_VECTOR_NAME not in annotator._viewer.layers:
        return None
    return presented(annotator)


# ---------------------------------------------------------------------------
# Before a sampler is applied
# ---------------------------------------------------------------------------


def test_without_tracks_nothing_can_be_applied(make_napari_viewer):
    annotator = TrackEditAnnotator(make_napari_viewer())

    assert not annotator._apply_button.enabled
    annotator._apply_sampler()
    assert annotator._edge_sampler is None


def test_tracks_loaded_later_enable_applying(make_napari_viewer, tracks):
    viewer = make_napari_viewer()
    annotator = TrackEditAnnotator(viewer)

    TracksViewer.get_instance(viewer).tracks_list.add_tracks(tracks, "test")

    assert annotator._apply_button.enabled
    assert "6 edges" in annotator._status_label.text()


def test_feature_table_has_edge_features_only(annotator):
    names = [name for name, _, _ in annotator._feature_rows]

    # flow and cost are structural, distance is a feature
    assert names == ["distance"]


# ---------------------------------------------------------------------------
# Applying a sampler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sampler_type, sampler_cls",
    [
        ("Random", RandomEdgeSampler),
        ("Trajectory", TrajectoryEdgeSampler),
        ("D-UCB", DUCBEdgeSampler),
    ],
)
def test_apply_creates_the_sampler(annotator, sampler_type, sampler_cls):
    annotator._sampler_type_combo.value = sampler_type

    annotator._apply_sampler()

    assert isinstance(annotator._edge_sampler, sampler_cls)
    assert annotator._edge_sampler.total_count() == 6


def test_apply_shows_the_edge_as_a_read_only_arrow(annotator, tracks):
    apply_random(annotator)
    src, tgt = presented(annotator)

    layer = annotator._viewer.layers[EDGE_VECTOR_NAME]
    assert not layer.editable
    assert len(layer.data) == 1
    start, direction = layer.data[0]
    np.testing.assert_allclose(start, tracks.get_position(src))
    np.testing.assert_allclose(
        np.asarray(start) + np.asarray(direction), tracks.get_position(tgt)
    )


def test_apply_selects_both_endpoints(annotator):
    apply_random(annotator)
    src, tgt = presented(annotator)

    assert set(annotator._tracks_viewer.selected_nodes) == {src, tgt}


def test_apply_moves_the_view_to_the_source_frame(annotator, tracks):
    apply_random(annotator)
    src, _ = presented(annotator)

    assert annotator._viewer.dims.current_step[0] == tracks.get_time(src)


def test_apply_locks_settings_and_enables_navigation(annotator):
    apply_random(annotator)

    assert not annotator._apply_button.enabled
    assert not annotator._sampler_type_combo.enabled
    assert annotator._next_button.enabled
    assert not annotator._previous_button.enabled


def test_edge_deleted_before_applying_is_not_sampled(annotator, tracks):
    UserDeleteEdge(tracks, (1, 4))

    apply_random(annotator)

    assert annotator._edge_sampler.total_count() == 5
    assert (1, 4) not in annotator._original_nxg.edges


def test_apply_snapshots_edge_features(annotator):
    apply_random(annotator)

    attrs = annotator._original_nxg.edges[1, 4]
    assert attrs["distance"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------


def test_next_without_editing_is_a_true_positive(annotator):
    apply_random(annotator)

    press_next(annotator)

    assert annotator._precision_panel.errors == [0]


def test_next_after_deleting_the_presented_edge_is_an_error(annotator, tracks):
    apply_random(annotator)
    edge = presented(annotator)

    UserDeleteEdge(tracks, edge)
    press_next(annotator)

    assert annotator._precision_panel.errors == [1]


def test_undoing_the_delete_restores_the_true_positive(annotator, tracks):
    apply_random(annotator)
    UserDeleteEdge(tracks, presented(annotator))
    tracks.action_history.undo()

    press_next(annotator)

    assert annotator._precision_panel.errors == [0]


def test_presented_edge_status_follows_edits(annotator, tracks):
    apply_random(annotator)
    assert "unchanged" in annotator._edge_label.text()

    UserDeleteEdge(tracks, presented(annotator))

    assert "removed" in annotator._edge_label.text()
    # the arrow stays where the edge was
    assert EDGE_VECTOR_NAME in annotator._viewer.layers


def test_edge_edited_off_presentation_is_skipped_and_an_error(annotator, tracks):
    apply_random(annotator)
    first = presented(annotator)
    other = next(e for e in annotator._original_nxg.edges if e != first)

    UserDeleteEdge(tracks, other)
    shown = [first]
    while (edge := press_next(annotator)) is not None:
        shown.append(edge)

    assert other not in shown
    assert sorted(shown) == sorted(set(annotator._original_nxg.edges) - {other})
    errors = annotator._precision_panel.errors
    # every edge has an error entry, and the edited one counts as an error
    assert len(errors) == 6
    assert sum(errors) == 1


def test_edit_undone_before_it_is_reached_is_shown_normally(annotator, tracks):
    apply_random(annotator)
    first = presented(annotator)
    other = next(e for e in annotator._original_nxg.edges if e != first)

    UserDeleteEdge(tracks, other)
    tracks.action_history.undo()
    shown = [first]
    while (edge := press_next(annotator)) is not None:
        shown.append(edge)

    assert other in shown
    assert sum(annotator._precision_panel.errors) == 0


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------


def test_previous_goes_back_to_the_last_shown_edge(annotator):
    apply_random(annotator)
    first = presented(annotator)
    press_next(annotator)

    annotator._display_previous_edge()

    assert presented(annotator) == first
    assert not annotator._previous_button.enabled


def test_previous_passes_over_skipped_edges(annotator, tracks):
    apply_random(annotator)
    first = presented(annotator)
    sampler = annotator._edge_sampler
    # delete the edge the sampler would show second, so it is skipped
    sampler.next()
    second = sampler.current()
    sampler.previous()
    UserDeleteEdge(tracks, second)

    third = press_next(annotator)
    annotator._display_previous_edge()

    assert third not in (first, second)
    assert presented(annotator) == first


def test_errors_are_kept_in_sampler_order_when_revisiting(annotator, tracks):
    apply_random(annotator)
    first = presented(annotator)
    press_next(annotator)
    annotator._display_previous_edge()

    UserDeleteEdge(tracks, first)
    press_next(annotator)

    # the first edge is now an error, the second has not been rewarded yet
    assert annotator._precision_panel.errors == [1]


def test_last_edge_finishes_annotating(annotator):
    apply_random(annotator)
    shown = 1
    while press_next(annotator) is not None:
        shown += 1

    assert shown == 6
    assert EDGE_VECTOR_NAME not in annotator._viewer.layers
    assert not annotator._next_button.enabled
    assert not annotator._previous_button.enabled
    assert annotator._precision_panel.errors == [0] * 6
    assert "Done" in annotator._edge_label.text()


def test_next_button_says_finish_on_the_last_edge(annotator):
    apply_random(annotator)
    for _ in range(5):
        assert annotator._next_button.text == "Next"
        press_next(annotator)

    assert annotator._next_button.text == "Finish"


def test_everything_edited_finishes_straight_away(annotator, tracks):
    apply_random(annotator)
    first = presented(annotator)
    for edge in list(annotator._original_nxg.edges):
        if edge != first:
            UserDeleteEdge(tracks, edge)

    assert press_next(annotator) is None
    errors = annotator._precision_panel.errors
    assert len(errors) == 6
    assert sum(errors) == 5


def test_edges_deleted_before_apply_all_skipped_finishes(annotator, tracks):
    for edge in [(1, 4), (4, 7), (2, 5), (5, 8), (3, 6), (6, 9)]:
        UserDeleteEdge(tracks, edge)

    annotator._apply_sampler()

    assert annotator._edge_sampler is None  # nothing to sample


# ---------------------------------------------------------------------------
# D-UCB and the precision estimate
# ---------------------------------------------------------------------------


def test_ducb_skipped_edges_reward_the_bandit(annotator, tracks):
    annotator._sampler_type_combo.value = "D-UCB"
    annotator._apply_sampler()
    sampler = annotator._edge_sampler
    first = presented(annotator)
    other = next(e for e in annotator._original_nxg.edges if e != first)

    UserDeleteEdge(tracks, other)
    while press_next(annotator) is not None:
        pass

    skipped = [i for i in range(sampler.total_count()) if sampler.is_skipped(i)]
    assert len(skipped) == 1
    assert sampler._history[skipped[0]][2] == 1.0


def test_precision_estimate_after_annotating(annotator):
    apply_random(annotator)
    press_next(annotator)
    press_next(annotator)

    annotator._precision_panel.estimate()

    assert annotator._precision_panel._label.text() == "1.000"


# ---------------------------------------------------------------------------
# Changing tracks
# ---------------------------------------------------------------------------


def test_new_tracks_reset_the_session(annotator, synthetic_tracked):
    apply_random(annotator)
    press_next(annotator)

    other = synthetic_tracked.as_funtracks()
    annotator._tracks_viewer.tracks_list.add_tracks(other, "other")

    assert annotator._edge_sampler is None
    assert annotator._edit_log is None
    assert EDGE_VECTOR_NAME not in annotator._viewer.layers
    assert annotator._precision_panel.errors == []
    assert annotator._apply_button.enabled
    assert annotator._sampler_type_combo.enabled


def test_edits_do_not_reset_the_session(annotator, tracks):
    apply_random(annotator)

    UserDeleteEdge(tracks, presented(annotator))

    assert annotator._edge_sampler is not None


# ---------------------------------------------------------------------------
# 3D + time
# ---------------------------------------------------------------------------


def test_3d_edge_gets_thick_slicing(make_napari_viewer, synthetic_tracked):
    detections = synthetic_tracked.tracked_detections.copy()
    detections["z"] = [2, 2, 2, 5, 5, 5, 8, 8, 8]
    tracked = synthetic_tracked.model_copy(
        update={"tracked_detections": detections, "location_keys": ["z", "y", "x"]}
    )
    viewer = make_napari_viewer()
    annotator = TrackEditAnnotator(viewer)
    TracksViewer.get_instance(viewer).tracks_list.add_tracks(
        tracked.as_funtracks(), "3d"
    )

    apply_random(annotator)
    src, tgt = presented(annotator)
    tracks = annotator._tracks

    layer = viewer.layers[EDGE_VECTOR_NAME]
    assert layer.data.shape == (1, 2, 3)
    assert str(layer.projection_mode) == "all"
    z_distance = abs(tracks.get_position(src)[0] - tracks.get_position(tgt)[0])
    assert viewer.dims.thickness[1] == pytest.approx(2 * (z_distance + 1))
    assert viewer.dims.current_step[1] == round(tracks.get_position(src)[0])
