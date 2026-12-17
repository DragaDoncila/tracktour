"""Tests for EditLog: edit tracking and the reward rule on a funtracks Tracks."""

import numpy as np
import pytest

pytest.importorskip("funtracks")

from funtracks.user_actions import (  # noqa: E402
    UserAddEdge,
    UserDeleteEdge,
    UserDeleteNode,
)

from tests.test_funtracks_io import tracked_with_seg  # noqa: E402,F401
from tracktour._napari.track_annotator.edit_tracker import EditLog  # noqa: E402


@pytest.fixture
def tracks(synthetic_tracked):
    """Three chains over 3 frames (funtracks ids): 1-4-7, 2-5-8, 3-6-9."""
    return synthetic_tracked.as_funtracks()


@pytest.fixture
def log(tracks):
    log = EditLog(tracks)
    yield log
    log.close()


def test_untouched_edge_is_a_true_positive(log):
    assert log.reward((1, 4)) == 0.0
    assert not log.touched_edges
    assert not log.is_touched((1, 4))


def test_deleting_the_edge_is_an_error(tracks, log):
    UserDeleteEdge(tracks, (1, 4))

    assert log.reward((1, 4)) == 1.0
    assert (1, 4) in log.touched_edges
    assert log.is_touched((1, 4))


def test_other_edges_are_not_touched(tracks, log):
    UserDeleteEdge(tracks, (1, 4))

    assert log.reward((2, 5)) == 0.0
    assert not log.is_touched((2, 5))


def test_undo_restores_the_reward(tracks, log):
    UserDeleteEdge(tracks, (1, 4))
    tracks.action_history.undo()

    assert log.reward((1, 4)) == 0.0
    # it was edited at some point, even though the edit was undone
    assert log.is_touched((1, 4))


def test_redo_removes_the_edge_again(tracks, log):
    UserDeleteEdge(tracks, (1, 4))
    tracks.action_history.undo()
    tracks.action_history.redo()

    assert log.reward((1, 4)) == 1.0


def test_deleting_an_endpoint_removes_the_edge(tracks, log):
    UserDeleteNode(tracks, 4)

    assert log.reward((1, 4)) == 1.0
    assert log.reward((4, 7)) == 1.0
    assert {(1, 4), (4, 7)} <= log.touched_edges


def test_deleting_a_middle_node_bridges_its_neighbours(tracks, log):
    UserDeleteNode(tracks, 4)

    # the new bridging edge is not one of the original edges, but is recorded
    assert tracks.graph_solution.has_edge(1, 7)
    assert (1, 7) in log.touched_edges


def test_undoing_a_node_delete_restores_its_edges(tracks, log):
    UserDeleteNode(tracks, 4)
    tracks.action_history.undo()

    assert log.reward((1, 4)) == 0.0
    assert log.reward((4, 7)) == 0.0


def test_adding_an_edge_is_recorded(tracks, log):
    UserDeleteEdge(tracks, (4, 7))
    UserAddEdge(tracks, (4, 8), force=True)

    assert (4, 8) in log.touched_edges
    assert log.reward((4, 8)) == 0.0


def test_numpy_edge_ids_are_accepted(tracks, log):
    import numpy as np

    UserDeleteEdge(tracks, (1, 4))
    removed = (np.int64(1), np.int64(4))
    kept = (np.int64(2), np.int64(5))

    assert log.reward(removed) == 1.0
    assert log.reward(kept) == 0.0
    assert log.is_touched(removed)
    assert not log.is_touched(kept)


def test_close_stops_recording(tracks):
    log = EditLog(tracks)
    log.close()

    UserDeleteEdge(tracks, (1, 4))

    assert not log.touched_edges


def test_edge_feature_columns_are_numeric_features_only(tracks):
    from tracktour._napari.track_annotator.edit_tracker import edge_feature_columns

    # flow and cost are structural, solution is a flag
    assert edge_feature_columns(tracks) == ["distance"]


def test_snapshot_is_not_changed_by_later_edits(tracks):
    from tracktour._napari.track_annotator.edit_tracker import snapshot_solution

    snapshot = snapshot_solution(tracks)
    UserDeleteEdge(tracks, (1, 4))

    assert set(snapshot.edges) == {(1, 4), (4, 7), (2, 5), (5, 8), (3, 6), (6, 9)}
    assert snapshot.edges[1, 4]["distance"] == pytest.approx(1.0)
    assert set(snapshot.nodes) == set(range(1, 10))
    assert all(type(n) is int for n in snapshot.nodes)


# ---------------------------------------------------------------------------
# Edge features derived from node features
# ---------------------------------------------------------------------------


@pytest.fixture
def tracks_with_seg(tracked_with_seg):
    """Tracks with masks: chains 1-4-7, 2-5-8, 3-6-9, labels 1, 2, 3 per frame."""
    tracked, seg = tracked_with_seg
    return tracked.as_funtracks(segmentation=seg), seg


def _derived_names(tracks):
    from tracktour._napari.track_annotator.edit_tracker import derived_edge_features

    return [f.display_name for f in derived_edge_features(tracks)]


def test_no_derived_features_until_node_features_are_enabled(tracks_with_seg):
    tracks, _ = tracks_with_seg

    assert _derived_names(tracks) == []


def test_no_derived_features_without_a_segmentation(tracks):
    assert _derived_names(tracks) == []


def test_enabled_node_features_become_edge_features(tracks_with_seg):
    tracks, _ = tracks_with_seg
    tracks.enable_features(["circularity", "ellipse_axis_radii"])

    assert _derived_names(tracks) == ["Circularity change", "Aspect ratio change"]


def test_node_features_that_are_not_wanted_are_left_out(tracks_with_seg):
    tracks, _ = tracks_with_seg
    tracks.enable_features(["area", "perimeter"])

    assert _derived_names(tracks) == []


def test_directions_default_to_what_suggests_an_error(tracks_with_seg):
    from tracktour._napari.track_annotator.edit_tracker import bandit_features

    tracks, _ = tracks_with_seg
    tracks.enable_features(["circularity"])
    by_name = {f.name: f for f in bandit_features(tracks)}

    assert by_name["circularity_change"].large_is_error
    assert by_name["distance"].large_is_error


def test_circularity_change_is_the_absolute_difference(tracks_with_seg):
    from tracktour._napari.track_annotator.edit_tracker import snapshot_solution

    tracks, _ = tracks_with_seg
    tracks.enable_features(["circularity"])
    tracks._set_node_attr(1, "circularity", 0.9)
    tracks._set_node_attr(4, "circularity", 0.6)

    snapshot = snapshot_solution(tracks)

    assert snapshot.edges[1, 4]["circularity_change"] == pytest.approx(0.3)
    assert snapshot.edges[4, 7]["circularity_change"] == pytest.approx(
        abs(tracks.get_node_attr(4, "circularity") - tracks.get_node_attr(7, "circularity"))
    )


def test_aspect_ratio_change_ignores_axis_order(tracks_with_seg):
    from tracktour._napari.track_annotator.edit_tracker import snapshot_solution

    tracks, _ = tracks_with_seg
    tracks.enable_features(["ellipse_axis_radii"])
    tracks._set_node_attr(1, "ellipse_axis_radii", [4.0, 2.0])  # aspect 2
    tracks._set_node_attr(4, "ellipse_axis_radii", [3.0, 3.0])  # aspect 1
    tracks._set_node_attr(2, "ellipse_axis_radii", [2.0, 4.0])  # aspect 2, swapped
    tracks._set_node_attr(5, "ellipse_axis_radii", [3.0, 3.0])  # aspect 1

    snapshot = snapshot_solution(tracks)

    assert snapshot.edges[1, 4]["ellipse_axis_radii_change"] == pytest.approx(0.5)
    assert snapshot.edges[2, 5]["ellipse_axis_radii_change"] == pytest.approx(0.5)


def test_each_intensity_channel_is_its_own_feature(tracks_with_seg):
    from funtracks.annotators import RegionpropsAnnotator

    from tracktour._napari.track_annotator.edit_tracker import snapshot_solution

    tracks, seg = tracks_with_seg
    frames = np.arange(3)[:, None, None]
    # mean intensity of a node: 10 * label + t, and 100 - 5 * t
    channel_a = seg.astype(float) * 10 + frames
    channel_b = np.full(seg.shape, 100.0) - 5 * frames
    annotator = next(a for a in tracks.annotators if isinstance(a, RegionpropsAnnotator))
    annotator.set_intensity_images([channel_a, channel_b], ["A", "B"])
    tracks.enable_features(["intensity"])

    assert _derived_names(tracks) == [
        "Mean intensity (A) change",
        "Mean intensity (B) change",
    ]
    snapshot = snapshot_solution(tracks)
    # node 1 -> 4: label 1, frames 0 -> 1
    assert snapshot.edges[1, 4]["intensity_change_0"] == pytest.approx(1 / 11)
    assert snapshot.edges[1, 4]["intensity_change_1"] == pytest.approx(5 / 100)
    assert snapshot.edges[4, 7]["intensity_change_1"] == pytest.approx(5 / 95)


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_missing_values_are_not_suspicious(tracks_with_seg, missing):
    from tracktour._napari.track_annotator.edit_tracker import snapshot_solution

    tracks, _ = tracks_with_seg
    tracks.enable_features(["circularity"])
    # the graph stores None as the default of the attribute (-1), nan stays nan
    tracks._set_node_attr(1, "circularity", missing)

    snapshot = snapshot_solution(tracks)

    assert snapshot.edges[1, 4]["circularity_change"] == 0.0
    assert all(
        np.isfinite(attrs["circularity_change"])
        for _, _, attrs in snapshot.edges(data=True)
    )


def test_unmeasured_axes_are_not_suspicious(tracks_with_seg):
    from tracktour._napari.track_annotator.edit_tracker import snapshot_solution

    tracks, _ = tracks_with_seg
    tracks.enable_features(["ellipse_axis_radii"])
    tracks._set_node_attr(1, "ellipse_axis_radii", [0.0, 0.0])

    snapshot = snapshot_solution(tracks)

    assert snapshot.edges[1, 4]["ellipse_axis_radii_change"] == 0.0


def _with_edge_columns(tracks, **columns):
    """Add numeric edge columns, as the solver does for its features."""
    import polars as pl

    for name, value in columns.items():
        tracks.graph_full.add_edge_attr_key(name, pl.Float64, value)
    return tracks


def test_tracktour_features_have_names_and_directions(tracks):
    from tracktour._napari.track_annotator.edit_tracker import bandit_features

    _with_edge_columns(
        tracks, softmax=0.5, chosen_neighbour_rank=1, sensitivity_diff=0.1
    )
    by_name = {f.name: f for f in bandit_features(tracks)}

    expected = {
        "softmax": ("Softmax", False),
        "distance": ("Distance", True),
        "chosen_neighbour_rank": ("Chosen neighbour rank", True),
        "sensitivity_diff": ("Sensitivity difference", False),
    }
    assert {
        name: (by_name[name].display_name, by_name[name].large_is_error)
        for name in expected
    } == expected


def test_iou_is_a_native_feature_with_the_same_kind_of_name(tracks_with_seg):
    from tracktour._napari.track_annotator.edit_tracker import bandit_features

    tracks, _ = tracks_with_seg
    tracks.enable_features(["iou"])
    by_name = {f.name: f for f in bandit_features(tracks)}

    assert by_name["iou"].display_name == "IoU"
    assert not by_name["iou"].large_is_error


def test_unknown_edge_columns_are_listed_under_their_own_name(tracks):
    from tracktour._napari.track_annotator.edit_tracker import bandit_features

    _with_edge_columns(tracks, my_score=1.0)
    by_name = {f.name: f for f in bandit_features(tracks)}

    assert by_name["my_score"].display_name == "my_score"
    assert not by_name["my_score"].large_is_error


def test_known_features_come_first_in_a_fixed_order(tracks):
    from tracktour._napari.track_annotator.edit_tracker import bandit_features

    _with_edge_columns(tracks, my_score=1.0, softmax=0.5)

    assert [f.name for f in bandit_features(tracks)] == [
        "softmax",
        "distance",
        "my_score",
    ]
