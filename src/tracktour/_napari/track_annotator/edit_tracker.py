"""Tracking of user edits made to a funtracks ``Tracks`` while annotating.

napari-track-edit lets the user edit any node or edge. The TrackAnnotator only
cares about two things:

* whether the edge it presented is still part of the solution, which decides
  the bandit reward (:meth:`EditLog.reward`), and
* which edges the user changed at all, so they are not presented again and can
  be counted as annotated at the end (:attr:`EditLog.touched_edges`).
"""

from typing import TYPE_CHECKING

import networkx as nx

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


def edge_feature_columns(tracks: "Tracks") -> list[str]:
    """Numeric edge attributes of the solution that can be bandit features."""
    schema = tracks.graph_solution.edge_attrs().schema
    return [
        name
        for name, dtype in schema.items()
        if dtype.is_numeric() and name not in _NON_FEATURE_EDGE_COLS
    ]


def snapshot_solution(tracks: "Tracks") -> nx.DiGraph:
    """Copy the current solution into a networkx graph.

    Nodes are funtracks node ids and edges carry the bandit features of
    :func:`edge_feature_columns`. Edits made afterwards do not change it, so it
    is the "original" solution that the annotator samples edges from.
    """
    graph = tracks.graph_solution
    features = edge_feature_columns(tracks)
    snapshot = nx.DiGraph()
    snapshot.add_nodes_from(int(node) for node in graph.node_ids())
    attrs = graph.edge_attrs().select(["source_id", "target_id", *features])
    for row in attrs.iter_rows(named=True):
        source = int(row.pop("source_id"))
        target = int(row.pop("target_id"))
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
