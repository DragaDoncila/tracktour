"""Tests for EditLog: edit tracking and the reward rule on a funtracks Tracks."""

import pytest

pytest.importorskip("funtracks")

from funtracks.user_actions import (  # noqa: E402
    UserAddEdge,
    UserDeleteEdge,
    UserDeleteNode,
)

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
