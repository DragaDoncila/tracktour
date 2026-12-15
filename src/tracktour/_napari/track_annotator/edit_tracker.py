"""Tracking of user edits made to a funtracks ``Tracks`` while annotating.

napari-track-edit lets the user edit any node or edge. The TrackAnnotator only
cares about two things:

* whether the edge it presented is still part of the solution, which decides
  the bandit reward (:meth:`EditLog.reward`), and
* which edges the user changed at all, so they are not presented again and can
  be counted as annotated at the end (:attr:`EditLog.touched_edges`).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from funtracks.data_model import Tracks

Edge = tuple[int, int]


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
