"""Tests for converting a solved Tracked into a funtracks Tracks."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("funtracks")

from tracktour._funtracks_io import (  # noqa: E402
    ID_OFFSET,
    ORIG_IDX_ATTR,
    ORIG_LABEL_ATTR,
    tracked_to_funtracks,
)


@pytest.fixture
def tracked_with_seg(synthetic_tracked):
    """synthetic_tracked plus a segmentation whose labels repeat across frames.

    Every detection is a 2x2 square at (y, x) with label 1, 2 or 3 depending on
    its row within the frame, so labels are only unique per frame.
    """
    tracked = synthetic_tracked
    dets = tracked.tracked_detections.copy()
    dets["label"] = [1, 2, 3] * 3
    for i, key in enumerate(["bbox-0", "bbox-1", "bbox-2", "bbox-3"]):
        dets[key] = [
            lambda y, x: y,
            lambda y, x: x,
            lambda y, x: y + 2,
            lambda y, x: x + 2,
        ][i](dets["y"], dets["x"])
    seg = np.zeros((3, 12, 12), dtype=np.uint16)
    for row in dets.itertuples():
        seg[row.t, row.y : row.y + 2, row.x : row.x + 2] = row.label
    tracked = tracked.model_copy(update={"tracked_detections": dets})
    return tracked, seg


def test_ids_are_offset_detection_indices(synthetic_tracked):
    tracks = tracked_to_funtracks(synthetic_tracked)

    expected = {int(i) + ID_OFFSET for i in synthetic_tracked.tracked_detections.index}
    assert set(tracks.nodes().tolist()) == expected
    assert min(tracks.nodes()) >= 1


def test_edges_are_offset_solution_edges(synthetic_tracked):
    tracks = tracked_to_funtracks(synthetic_tracked)

    expected = {
        (int(u) + ID_OFFSET, int(v) + ID_OFFSET)
        for u, v in zip(
            synthetic_tracked.tracked_edges["u"],
            synthetic_tracked.tracked_edges["v"],
        )
    }
    attrs = tracks.graph_solution.edge_attrs()
    got = set(zip(attrs["source_id"].to_list(), attrs["target_id"].to_list()))
    assert got == expected


def test_edge_features_become_edge_attributes(synthetic_tracked):
    tracks = tracked_to_funtracks(synthetic_tracked)

    attrs = tracks.graph_solution.edge_attrs()
    for col in ("distance", "cost", "flow"):
        assert col in attrs.columns
    # tracktour edge 0 -> 3 is funtracks edge 1 -> 4
    row = attrs.filter((attrs["source_id"] == 1) & (attrs["target_id"] == 4))
    assert len(row) == 1
    assert row["distance"][0] == pytest.approx(1.0)
    assert row["cost"][0] == pytest.approx(0.1)


def test_node_time_position_and_origin_attrs(synthetic_tracked):
    tracks = tracked_to_funtracks(synthetic_tracked)
    dets = synthetic_tracked.tracked_detections

    for idx, row in dets.iterrows():
        node = int(idx) + ID_OFFSET
        assert tracks.get_time(node) == row["t"]
        np.testing.assert_allclose(tracks.get_position(node), [row["y"], row["x"]])
        assert tracks.get_node_attr(node, ORIG_IDX_ATTR) == idx
        assert tracks.get_node_attr(node, ORIG_LABEL_ATTR) == row["label"]


def test_merge_edges_are_kept(synthetic_tracked):
    # tracktour allows merges: give detection 3 a second parent (1 -> 3)
    merge_edge = pd.DataFrame(
        {"u": [1], "v": [3], "flow": [1], "cost": [0.5], "distance": [2.0]}
    )
    edges = pd.concat([synthetic_tracked.tracked_edges, merge_edge], ignore_index=True)
    merged = synthetic_tracked.model_copy(update={"tracked_edges": edges})

    tracks = tracked_to_funtracks(merged)

    assert set(tracks.predecessors(3 + ID_OFFSET)) == {0 + ID_OFFSET, 1 + ID_OFFSET}


def test_no_segmentation_means_no_segmentation_view(synthetic_tracked):
    assert tracked_to_funtracks(synthetic_tracked).segmentation is None


def test_segmentation_pixels_equal_node_ids(tracked_with_seg):
    tracked, seg = tracked_with_seg
    tracks = tracked_to_funtracks(tracked, segmentation=seg)

    assert tracks.segmentation is not None
    assert tuple(tracks.segmentation.shape) == seg.shape
    for idx, row in tracked.tracked_detections.iterrows():
        node = int(idx) + ID_OFFSET
        frame = np.asarray(tracks.segmentation[int(row["t"])])
        assert frame[int(row["y"]), int(row["x"])] == node
    # background untouched
    assert np.asarray(tracks.segmentation[0])[11, 11] == 0


def test_labels_repeating_across_frames_get_distinct_ids(tracked_with_seg):
    tracked, seg = tracked_with_seg
    tracks = tracked_to_funtracks(tracked, segmentation=seg)

    nodes_by_label = {}
    for node in tracks.nodes():
        nodes_by_label.setdefault(
            tracks.get_node_attr(int(node), ORIG_LABEL_ATTR), []
        ).append(int(node))
    # label 1 appears in all 3 frames, with 3 different node ids
    assert len(set(nodes_by_label[1])) == 3


def test_scale_is_applied_with_time(synthetic_tracked):
    tracks = tracked_to_funtracks(synthetic_tracked, scale=(2.0, 3.0))

    assert list(tracks.scale) == [1.0, 2.0, 3.0]


def test_segmentation_without_bboxes_raises(synthetic_tracked):
    seg = np.zeros((3, 12, 12), dtype=np.uint16)

    with pytest.raises(ValueError, match="bbox"):
        tracked_to_funtracks(synthetic_tracked, segmentation=seg)


def test_as_funtracks_method_delegates(synthetic_tracked):
    tracks = synthetic_tracked.as_funtracks()

    assert len(tracks.nodes()) == len(synthetic_tracked.tracked_detections)
