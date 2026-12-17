"""Conversion of a solved ``Tracked`` into a funtracks ``Tracks``.

A funtracks ``Tracks`` is the data model napari-track-edit edits. Two details
of that model drive the conversion:

* Node ids must be >= 1 (0 is the segmentation background) and the pixel value
  of a node's mask equals its node id. Tracktour's node ids are 0-based row
  indices of ``tracked_detections`` and its ``value_key`` (label) is only unique
  within a frame. We therefore use ``id = detection_index + ID_OFFSET`` and keep
  the original index and label as node attributes.
* The segmentation is not a dense array: it is rendered from per-node masks.
  Masks are cut out of the input segmentation using the ``bbox-*`` columns that
  ``extract_im_centers`` stores on each detection.

funtracks is an optional dependency (``tracktour[napari]``) and is imported
lazily.
"""

from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from funtracks.data_model import Tracks

    from ._tracker import Tracked

# funtracks node ids start at 1; id = tracktour detection index + ID_OFFSET
ID_OFFSET = 1

# Node attributes recording where a funtracks node came from
ORIG_IDX_ATTR = "tracktour_idx"
ORIG_LABEL_ATTR = "tracktour_label"

_TIME_KEY = "t"
_POS_KEY = "pos"


def _bbox_columns(n_spatial: int) -> list[str]:
    return [f"bbox-{i}" for i in range(2 * n_spatial)]


def _edge_feature_columns(edges: pd.DataFrame) -> list[str]:
    """Numeric edge columns (excluding endpoints) that can become edge attributes."""
    return [
        c
        for c in edges.columns
        if c not in ("u", "v") and pd.api.types.is_numeric_dtype(edges[c])
    ]


def tracked_to_funtracks(
    tracked: "Tracked",
    segmentation: Optional[np.ndarray] = None,
    scale: Optional[Sequence[float]] = None,
) -> "Tracks":
    """Build a funtracks ``Tracks`` from a solved ``Tracked``.

    Parameters
    ----------
    tracked : Tracked
        Solved tracking result. Its ``tracked_detections`` provide the nodes
        (node id = detection index + ``ID_OFFSET``) and ``tracked_edges`` the
        solution edges. Every numeric edge column (e.g. ``distance``,
        ``softmax``) becomes an edge attribute so bandit arms are available in
        the edited graph.
    segmentation : np.ndarray, optional
        Segmentation the detections were extracted from, shaped (t, [z], y, x).
        If given, a per-node mask is stored so napari-track-edit can show and
        edit the segmentation. The detections must carry ``bbox-*`` columns and
        a ``value_key`` (label) column.
    scale : sequence of float, optional
        Spatial scale (without time). Prepended with 1 for time.

    Returns
    -------
    funtracks.data_model.Tracks

    Raises
    ------
    ImportError
        If funtracks is not installed.
    ValueError
        If a segmentation is given but the detections lack bounding boxes or
        labels.
    """
    try:
        import tracksdata as td
        from funtracks.data_model import Tracks
        from funtracks.utils.tracksdata_utils import create_empty_graph
        from tracksdata.nodes._mask import Mask
    except ImportError as e:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "Converting to funtracks requires the napari extra: "
            "pip install 'tracktour[napari]'"
        ) from e

    detections = tracked.tracked_detections
    edges = tracked.tracked_edges
    location_keys = list(tracked.location_keys)
    n_spatial = len(location_keys)
    ndim = n_spatial + 1

    with_masks = segmentation is not None
    if with_masks:
        bbox_cols = _bbox_columns(n_spatial)
        missing = [c for c in bbox_cols if c not in detections.columns]
        if missing or tracked.value_key not in detections.columns:
            raise ValueError(
                "Cannot build segmentation masks: detections need columns "
                f"{bbox_cols} and '{tracked.value_key}' (as produced by "
                f"extract_im_centers). Missing: "
                f"{missing or [tracked.value_key]}."
            )

    edge_cols = _edge_feature_columns(edges)
    edge_defaults = [
        0.0 if pd.api.types.is_float_dtype(edges[c]) else 0 for c in edge_cols
    ]

    node_attributes = [_POS_KEY, ORIG_IDX_ATTR, ORIG_LABEL_ATTR]
    node_defaults: list = [0.0, 0, 0]
    if with_masks:
        node_attributes += [td.DEFAULT_ATTR_KEYS.MASK, td.DEFAULT_ATTR_KEYS.BBOX]
        node_defaults += [0, 0]

    graph = create_empty_graph(
        node_attributes=node_attributes,
        node_default_values=node_defaults,
        edge_attributes=edge_cols,
        edge_default_values=edge_defaults,
        ndim=ndim,
    )

    ids = [int(i) + ID_OFFSET for i in detections.index]
    times = detections[tracked.frame_key].to_numpy()
    positions = detections[location_keys].to_numpy(dtype=float)
    labels = (
        detections[tracked.value_key].to_numpy()
        if tracked.value_key in detections.columns
        else np.zeros(len(detections), dtype=int)
    )

    nodes = []
    frame_cache: dict[int, np.ndarray] = {}
    for row, (idx, t, pos, label) in enumerate(
        zip(detections.index, times, positions, labels, strict=True)
    ):
        node = {
            "t": int(t),
            _POS_KEY: pos,
            ORIG_IDX_ATTR: int(idx),
            ORIG_LABEL_ATTR: int(label),
            "solution": True,
        }
        if with_masks:
            bbox = detections.iloc[row][bbox_cols].to_numpy().astype(np.int64)
            if int(t) not in frame_cache:
                frame_cache.clear()  # detections are time-ordered; keep one frame
                frame_cache[int(t)] = np.asarray(segmentation[int(t)])
            frame = frame_cache[int(t)]
            slices = tuple(slice(bbox[i], bbox[i + n_spatial]) for i in range(n_spatial))
            mask_im = frame[slices] == label
            node[td.DEFAULT_ATTR_KEYS.MASK] = Mask(mask_im, bbox=bbox)
            node[td.DEFAULT_ATTR_KEYS.BBOX] = bbox
        nodes.append(node)

    graph.bulk_add_nodes(nodes=nodes, indices=ids)

    edge_records = []
    for rec in edges[["u", "v", *edge_cols]].to_dict(orient="records"):
        edge_rec = {
            "source_id": int(rec["u"]) + ID_OFFSET,
            "target_id": int(rec["v"]) + ID_OFFSET,
            "solution": True,
        }
        for c in edge_cols:
            edge_rec[c] = rec[c]
        edge_records.append(edge_rec)
    if edge_records:
        graph.bulk_add_edges(edge_records)

    if with_masks:
        graph._update_metadata(shape=tuple(segmentation.shape))

    tracks_kwargs = {"ndim": ndim, "time_attr": _TIME_KEY, "pos_attr": _POS_KEY}
    if scale is not None:
        tracks_kwargs["scale"] = [1.0, *[float(s) for s in scale]]
    return Tracks(graph, **tracks_kwargs)
