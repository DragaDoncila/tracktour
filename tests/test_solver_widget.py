"""Tests for the TrackingSolver widget's hand-off to napari-track-edit."""

import numpy as np
import pytest

pytest.importorskip("napari_track_edit")

from napari.utils._proxies import PublicOnlyProxy  # noqa: E402
from napari_track_edit._nte_app import NTEApp  # noqa: E402
from napari_track_edit.data_views import TracksViewer  # noqa: E402

from tracktour._funtracks_io import ID_OFFSET, ORIG_LABEL_ATTR  # noqa: E402
from tracktour._napari._solver import TrackingSolver  # noqa: E402


@pytest.fixture(autouse=True)
def reset_tracks_viewer():
    """TracksViewer is a per-process singleton; don't leak it between tests."""
    if hasattr(NTEApp, "_instance"):
        del NTEApp._instance
    if hasattr(TracksViewer, "_instance"):
        del TracksViewer._instance
    yield
    if hasattr(TracksViewer, "_instance"):
        instance = TracksViewer._instance
        if getattr(instance, "viewer", None) is not None:
            instance.viewer.keymap.clear()
        del TracksViewer._instance


@pytest.fixture
def two_cell_segmentation():
    """4 frames, 2 cells drifting right. Labels restart at 1 each frame."""
    seg = np.zeros((4, 30, 30), dtype=np.uint16)
    for t in range(4):
        seg[t, 4:7, 4 + 2 * t : 7 + 2 * t] = 1
        seg[t, 20:23, 4 + 2 * t : 7 + 2 * t] = 2
    return seg


@pytest.fixture
def solver_with_solution(make_napari_viewer, two_cell_segmentation):
    viewer = make_napari_viewer()
    seg_layer = viewer.add_labels(two_cell_segmentation, name="seg")
    solver = TrackingSolver(viewer)
    solver._input_layer_combo.value = seg_layer
    solver._n_children_spin.value = 2
    solver._solve_graph()
    return viewer, solver


def test_send_button_disabled_until_solved(make_napari_viewer):
    solver = TrackingSolver(make_napari_viewer())

    assert not solver._send_to_track_edit_button.enabled


def test_send_button_enabled_after_solve(solver_with_solution):
    _, solver = solver_with_solution

    assert solver._send_to_track_edit_button.enabled


def test_send_to_track_edit_loads_tracks(
    solver_with_solution, two_cell_segmentation
):
    viewer, solver = solver_with_solution

    solver._send_to_track_edit()

    tracks = TracksViewer.get_instance(viewer).tracks
    assert tracks is not None
    # 4 frames x 2 cells, every detection becomes a node
    assert len(tracks.nodes()) == 8
    assert min(tracks.nodes()) >= ID_OFFSET
    # one chain per cell: 3 edges each
    assert tracks.graph_solution.num_edges() == 6
    # segmentation pixel values are the node ids, not the per-frame labels
    seg = tracks.segmentation
    assert seg is not None
    for node in tracks.nodes():
        node = int(node)
        t = int(tracks.get_time(node))
        y, x = (int(round(p)) for p in tracks.get_position(node))
        assert np.asarray(seg[t])[y, x] == node
        assert tracks.get_node_attr(node, ORIG_LABEL_ATTR) in (1, 2)


def test_send_to_track_edit_opens_editing_widgets(solver_with_solution, qtbot):
    viewer, solver = solver_with_solution

    solver._send_to_track_edit()

    expected = {"Lineage View", "Editing && Selection", "Tracks List"}
    qtbot.waitUntil(lambda: expected <= set(viewer.window.dock_widgets))


def test_send_to_track_edit_with_proxied_viewer(solver_with_solution):
    """When launched from the plugin menu, the solver only gets a viewer proxy."""
    viewer, solver = solver_with_solution
    solver._viewer = PublicOnlyProxy(viewer)

    solver._send_to_track_edit()

    assert "Lineage View" in viewer.window.dock_widgets
    assert TracksViewer.get_instance(viewer).tracks is not None


def test_send_to_track_edit_carries_edge_features(solver_with_solution):
    viewer, solver = solver_with_solution

    solver._send_to_track_edit()

    attrs = TracksViewer.get_instance(viewer).tracks.graph_solution.edge_attrs()
    assert "distance" in attrs.columns


def test_send_without_solution_does_nothing(make_napari_viewer):
    viewer = make_napari_viewer()
    solver = TrackingSolver(viewer)

    solver._send_to_track_edit()

    # nothing solved, so no TracksViewer was even created
    assert not hasattr(TracksViewer, "_instance")
