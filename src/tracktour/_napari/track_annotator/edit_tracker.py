"""Tracking of user edits made to a funtracks ``Tracks`` while annotating.

napari-track-edit lets the user edit any node or edge. The TrackAnnotator only
cares about two things:

* whether the edge it presented is still part of the solution, which decides
  the bandit reward (:meth:`EditLog.reward`), and
* which edges the user changed at all, so they are not presented again and can
  be counted as annotated at the end (:attr:`EditLog.touched_edges`).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import networkx as nx
import numpy as np

if TYPE_CHECKING:
    from funtracks.data_model import Tracks

Edge = tuple[int, int]

# Numeric edge attributes that are structural or intermediate, never offered as
# bandit features.
_NON_FEATURE_EDGE_COLS = frozenset(
    {
        "edge_id",
        "source_id",
        "target_id",
        "solution",
        "flow",
        "capacity",
        "cost",
        "index",
        "model_lb",
        "model_ub",
        "bandit_rank",
        "bandit_arm",
        "sa_obj_low",
        "sa_obj_up",
        "softmax_entropy",
        "parental_softmax",
    }
)


# Edge attributes whose meaning we know: display name, and whether a large
# value suggests an error (otherwise a small one does).
#
# * softmax: probability of this parent among the candidates of the target
# * distance: how far the cell moved
# * chosen_neighbour_rank: rank of the target among the neighbours of the
#   source, by distance
# * sensitivity_diff: how far the edge's cost is from flipping the decision of
#   the solver, so a small value is a decision close to the boundary
# * iou: overlap of the masks of the two endpoints (computed by track-edit)
_EDGE_FEATURES: dict[str, tuple[str, bool]] = {
    "softmax": ("Softmax", False),
    "distance": ("Distance", True),
    "chosen_neighbour_rank": ("Chosen neighbour rank", True),
    "sensitivity_diff": ("Sensitivity difference", False),
    "iou": ("IoU", False),
}


def edge_feature_columns(tracks: "Tracks") -> list[str]:
    """Numeric edge attributes of the solution that can be bandit features."""
    schema = tracks.graph_solution.edge_attrs().schema
    return [
        name
        for name, dtype in schema.items()
        if dtype.is_numeric() and name not in _NON_FEATURE_EDGE_COLS
    ]


# How a node feature of the regionprops annotator becomes a score per edge, by
# the name of the annotator attribute that holds the feature's key (the key
# itself can differ between tracks, so it is looked up, not written here).
#
# * "abs": absolute difference between the two endpoints
# * "relative": difference relative to the larger value, so it does not depend
#   on units or cell size
# * "aspect": relative difference of the aspect ratio (largest / smallest
#   radius), which does not depend on the order of the axes
_NODE_FEATURE_DELTAS = (
    ("circularity_key", "abs"),
    ("intensity_key", "relative"),
    ("ellipse_axis_radii_key", "aspect"),
)


@dataclass(frozen=True)
class BanditFeature:
    """An edge score the bandit sampler can use as an arm.

    Parameters
    ----------
    name : str
        Edge attribute name in the snapshot of the solution.
    display_name : str
        Name to show to the user.
    large_is_error : bool
        Whether large values suggest an error, which is the default direction
        shown for the feature.
    node_key : str, optional
        For scores derived from a node feature: its key on the tracks.
    kind : str, optional
        For derived scores: "abs", "relative" or "aspect".
    channel : int, optional
        For derived scores of a feature with a value per channel: the channel.
    """

    name: str
    display_name: str
    large_is_error: bool = False
    node_key: Optional[str] = None
    kind: Optional[str] = None
    channel: Optional[int] = None


def _regionprops_annotator(tracks: "Tracks"):
    """The annotator that measures node features, None without a segmentation."""
    from funtracks.annotators import RegionpropsAnnotator

    return next(
        (a for a in tracks.annotators if isinstance(a, RegionpropsAnnotator)), None
    )


def derived_edge_features(tracks: "Tracks") -> list[BanditFeature]:
    """Edge scores derived from the node features the user enabled.

    These are the differences between the two endpoints of an edge in
    circularity, mean intensity (one score per channel) and ellipse axes aspect
    ratio. Only features that are enabled on ``tracks`` are included, so the
    result is empty without a segmentation.
    """
    annotator = _regionprops_annotator(tracks)
    if annotator is None:
        return []
    derived = []
    for key_attr, kind in _NODE_FEATURE_DELTAS:
        key = getattr(annotator, key_attr)
        if key not in tracks.features:
            continue
        feature = tracks.features[key]
        display_name = feature.get("display_name", key)
        if kind == "relative" and feature["num_values"] > 1:
            # one score per channel
            names = feature.get("value_names") or [
                f"{display_name} {i}" for i in range(feature["num_values"])
            ]
            for channel, name in enumerate(names):
                derived.append(
                    BanditFeature(
                        f"{key}_change_{channel}", f"{name} change", True, key, kind, channel
                    )
                )
        elif kind == "aspect":
            derived.append(
                BanditFeature(
                    f"{key}_change", "Aspect ratio change", True, key, kind
                )
            )
        else:
            derived.append(
                BanditFeature(
                    f"{key}_change", f"{display_name} change", True, key, kind
                )
            )
    return derived


def bandit_features(tracks: "Tracks") -> list[BanditFeature]:
    """All edge scores that can be bandit arms: edge attributes, then derived.

    Edge attributes that are not in :data:`_EDGE_FEATURES` are listed under
    their own name, with small values suggesting an error.
    """
    columns = edge_feature_columns(tracks)
    known = [c for c in _EDGE_FEATURES if c in columns]
    unknown = [c for c in columns if c not in _EDGE_FEATURES]
    native = [
        BanditFeature(c, *_EDGE_FEATURES[c]) if c in _EDGE_FEATURES else BanditFeature(c, c)
        for c in known + unknown
    ]
    return native + derived_edge_features(tracks)


def _node_values(tracks: "Tracks", key: str) -> tuple[np.ndarray, np.ndarray]:
    """Node ids and the values of a node feature as an (n_nodes, n_values) array.

    Missing values are NaN. The graph stores a missing measurement as the
    default of the attribute (for example -1 for circularity), which is not a
    real measurement, so values equal to it are treated as missing.
    """
    graph = tracks.graph_solution
    nodes = graph.node_attrs(attr_keys=["node_id", key])
    ids = nodes["node_id"].to_numpy()
    values = np.array(
        [np.nan if v is None else v for v in nodes[key].to_list()], dtype=float
    ).reshape(len(ids), -1)
    default = graph._node_attr_schemas()[key].default_value
    if default is not None:
        default = np.broadcast_to(np.asarray(default, dtype=float), values.shape[1:])
        values[np.all(values == default, axis=1)] = np.nan
    return ids, values


def _edge_scores(
    feature: BanditFeature,
    ids: np.ndarray,
    values: np.ndarray,
    sources: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    """Score of every edge, with 0 (nothing suspicious) where a value is missing."""
    if feature.kind == "aspect":
        with np.errstate(divide="ignore", invalid="ignore"):
            values = (values.max(axis=1) / values.min(axis=1))[:, None]
    elif feature.channel is not None:
        values = values[:, [feature.channel]]
    order = np.argsort(ids)
    source_values = values[order[np.searchsorted(ids, sources, sorter=order)], 0]
    target_values = values[order[np.searchsorted(ids, targets, sorter=order)], 0]
    difference = np.abs(source_values - target_values)
    if feature.kind in ("relative", "aspect"):
        largest = np.maximum(np.abs(source_values), np.abs(target_values))
        with np.errstate(divide="ignore", invalid="ignore"):
            difference = np.where(largest > 0, difference / largest, 0.0)
    return np.nan_to_num(difference, nan=0.0, posinf=0.0, neginf=0.0)


def snapshot_solution(tracks: "Tracks") -> nx.DiGraph:
    """Copy the current solution into a networkx graph.

    Nodes are funtracks node ids and edges carry every bandit feature of
    :func:`bandit_features`. Edits made afterwards do not change it, so it is
    the "original" solution that the annotator samples edges from.
    """
    graph = tracks.graph_solution
    features = bandit_features(tracks)
    native = [f.name for f in features if f.node_key is None]
    edges = graph.edge_attrs().select(["source_id", "target_id", *native])

    sources = edges["source_id"].to_numpy()
    targets = edges["target_id"].to_numpy()
    derived: dict[str, np.ndarray] = {}
    node_values: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for feature in features:
        if feature.node_key is None:
            continue
        if feature.node_key not in node_values:
            node_values[feature.node_key] = _node_values(tracks, feature.node_key)
        ids, values = node_values[feature.node_key]
        derived[feature.name] = _edge_scores(feature, ids, values, sources, targets)

    snapshot = nx.DiGraph()
    snapshot.add_nodes_from(int(node) for node in graph.node_ids())
    for i, row in enumerate(edges.iter_rows(named=True)):
        source = int(row.pop("source_id"))
        target = int(row.pop("target_id"))
        row.update({name: float(scores[i]) for name, scores in derived.items()})
        snapshot.add_edge(source, target, **row)
    return snapshot


class EditLog:
    """Records which edges of a ``Tracks`` were added or removed by edits.

    Listens to ``tracks.action_applied``, which funtracks emits for every atomic
    action, including the ones applied by undo and redo.

    Parameters
    ----------
    tracks : funtracks.data_model.Tracks
        The tracks being edited. Edges are ``(source_id, target_id)`` pairs of
        funtracks node ids.
    """

    def __init__(self, tracks: "Tracks"):
        self._tracks = tracks
        self.touched_edges: set[Edge] = set()
        tracks.action_applied.connect(self._on_action_applied)

    def _on_action_applied(self, action) -> None:
        from funtracks.actions import AddEdge, DeleteEdge

        if isinstance(action, (AddEdge, DeleteEdge)):
            source, target = action.edge
            # ids may be numpy integers when they come from a layer click
            self.touched_edges.add((int(source), int(target)))

    def reward(self, edge: Edge) -> float:
        """Bandit reward for ``edge``: 0.0 if it is still in the solution, else 1.0.

        This depends only on the current state, so undoing an edit restores the
        reward. Moving an edge's endpoints without removing it keeps it a true
        positive.
        """
        source, target = int(edge[0]), int(edge[1])
        return 0.0 if self._tracks.graph_solution.has_edge(source, target) else 1.0

    def is_touched(self, edge: Edge) -> bool:
        """Whether an edit added or removed ``edge`` at any point."""
        return (int(edge[0]), int(edge[1])) in self.touched_edges

    def close(self) -> None:
        """Stop listening to ``tracks``."""
        self._tracks.action_applied.disconnect(self._on_action_applied)
