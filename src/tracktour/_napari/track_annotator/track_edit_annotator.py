"""Annotate the edges of a solution with napari-track-edit.

Instead of editing a single presented edge in a dedicated layer, the user edits
the tracks with napari-track-edit's own widgets and shortcuts, any node or edge
at any time. The annotator only does the sampling: it presents one edge at a
time, and when the user moves on, the edge counts as correct if it is still in
the solution and as an error if it is not.

Edges that were edited while another edge was presented are not shown again
when the sampler reaches them: they are skipped and count as errors.
"""

from typing import TYPE_CHECKING, Optional

import numpy as np
from magicgui.widgets import PushButton, create_widget
from napari.utils.notifications import show_info
from qtpy.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .edit_tracker import (
    BanditFeature,
    EditLog,
    bandit_features,
    snapshot_solution,
)
from .precision_panel import PrecisionPanel
from .samplers import (
    DUCBEdgeSampler,
    EdgeSampler,
    RandomEdgeSampler,
    TrajectoryEdgeSampler,
)
from .utils import (
    compute_zoom_for_two_points,
    get_region_center,
    get_separator_widget,
)

if TYPE_CHECKING:
    import napari

EDGE_VECTOR_NAME = "Current Edge"
VECTOR_COLOR = [1, 1, 1, 1]
VECTOR_WIDTH = 0.3


class TrackEditAnnotator(QWidget):
    """Sample edges of the tracks shown in napari-track-edit and annotate them.

    The tracks are the ones currently displayed by the napari-track-edit
    ``TracksViewer``. The solution at the moment "Apply Sampler" is pressed is
    the original one that edges are sampled from.
    """

    def __init__(self, viewer: "napari.viewer.Viewer") -> None:
        super().__init__()
        from napari_track_edit.data_views import TracksViewer

        self._viewer = viewer
        self._tracks_viewer = TracksViewer.get_instance(viewer)
        self._tracks = None  # the tracks a session was started on
        self._edit_log: Optional[EditLog] = None
        self._edge_sampler: Optional[EdgeSampler] = None
        self._original_nxg = None  # solution when the sampler was applied
        self._feature_rows: list[tuple] = []  # (name, QCheckBox, QToggleSwitch)

        self._status_label = QLabel()
        self._sampler_settings = self._build_sampler_settings()

        self._previous_button = PushButton(text="Previous")
        self._previous_button.clicked.connect(self._display_previous_edge)
        self._next_button = PushButton(text="Next")
        self._next_button.clicked.connect(self._display_next_edge)
        button_layout = QHBoxLayout()
        button_layout.addWidget(self._previous_button.native)
        button_layout.addWidget(self._next_button.native)

        self._edge_label = QLabel()
        self._precision_panel = PrecisionPanel(viewer, lambda: self._edge_sampler)

        layout = QVBoxLayout()
        layout.addWidget(self._status_label)
        layout.addWidget(get_separator_widget())
        layout.addWidget(self._sampler_settings)
        layout.addWidget(get_separator_widget())
        layout.addLayout(button_layout)
        layout.addWidget(self._edge_label)
        layout.addWidget(get_separator_widget())
        layout.addWidget(self._precision_panel)
        layout.addStretch()
        self.setLayout(layout)

        self._tracks_viewer.tracks_updated.connect(self._on_tracks_updated)
        self._on_tracks_updated()

    # ------------------------------------------------------------------
    # Tracks
    # ------------------------------------------------------------------

    def _on_tracks_updated(self, *_) -> None:
        """Start from scratch when the viewer shows different tracks.

        The viewer also emits this after every edit, which is not a change of
        tracks.
        """
        tracks = self._tracks_viewer.tracks
        if tracks is self._tracks and tracks is not None:
            # e.g. the user enabled a feature. The arms of a running sampler
            # can't change, so only look at features before one is applied.
            if self._edge_sampler is None:
                self._refresh_feature_table()
            return
        self._reset_session()
        self._tracks = tracks
        if tracks is None:
            self._status_label.setText(
                "No tracks loaded in napari-track-edit. "
                "Send a solution to it from the solver."
            )
            self._apply_button.enabled = False
            return
        self._refresh_feature_table()
        self._apply_button.enabled = tracks.graph_solution.num_edges() > 0

    def _refresh_feature_table(self) -> None:
        """List the features available now, keeping the user's choices."""
        tracks = self._tracks_viewer.tracks
        features = bandit_features(tracks)
        n_edges = tracks.graph_solution.num_edges()
        self._status_label.setText(f"{n_edges} edges, {len(features)} features")
        if [f.name for f in features] != [n for n, _, _ in self._feature_rows]:
            self._build_feature_table(features)

    def _reset_session(self) -> None:
        """Forget the current annotation session and unlock the settings."""
        if self._edit_log is not None:
            self._edit_log.close()
        if self._tracks is not None:
            self._tracks.refresh.disconnect(self._on_tracks_refresh)
        self._edit_log = None
        self._edge_sampler = None
        self._original_nxg = None
        self._remove_edge_layer()
        self._precision_panel.clear()
        self._precision_panel.set_estimate_enabled(False)
        self._previous_button.enabled = False
        self._next_button.enabled = False
        self._next_button.text = "Next"
        self._edge_label.setText("")
        self._set_settings_enabled(True)

    # ------------------------------------------------------------------
    # Sampler settings
    # ------------------------------------------------------------------

    def _build_sampler_settings(self):
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QScrollArea
        from superqt import QCollapsible

        collapsible = QCollapsible("Sampler Settings")

        self._sampler_type_combo = create_widget(
            value="Random",
            options={"choices": ["Random", "Trajectory", "D-UCB"]},
            widget_type="ComboBox",
            label="Sampler Type",
        )
        self._sampler_type_combo.changed.connect(self._on_sampler_type_changed)
        collapsible.addWidget(self._sampler_type_combo.native)

        self._feature_scroll = QScrollArea()
        self._feature_scroll.setWidgetResizable(True)
        self._feature_scroll.setMaximumHeight(240)
        self._feature_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._feature_table_widget = QWidget()
        self._feature_table_layout = QVBoxLayout()
        self._feature_table_layout.setContentsMargins(0, 0, 0, 0)
        self._feature_table_widget.setLayout(self._feature_table_layout)
        self._feature_scroll.setWidget(self._feature_table_widget)
        self._feature_scroll.setVisible(False)
        collapsible.addWidget(self._feature_scroll)

        self._apply_button = PushButton(text="Apply Sampler")
        self._apply_button.clicked.connect(self._apply_sampler)
        self._apply_button.enabled = False
        collapsible.addWidget(self._apply_button.native)
        collapsible.expand(animate=False)
        return collapsible

    def _on_sampler_type_changed(self, value) -> None:
        self._feature_scroll.setVisible(value == "D-UCB")
        self._sampler_settings.expand(animate=False)

    def _build_feature_table(self, features: list[BanditFeature]) -> None:
        from superqt import QToggleSwitch

        # keep what the user chose for the features that are still there
        chosen = {
            name: (use_cb.isChecked(), toggle.isChecked())
            for name, use_cb, toggle in self._feature_rows
        }
        while self._feature_table_layout.count():
            item = self._feature_table_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._feature_rows.clear()

        for feature in features:
            col = feature.name
            use, large_is_error = chosen.get(col, (True, feature.large_is_error))
            row = QWidget()
            row_layout = QHBoxLayout()
            row_layout.setContentsMargins(0, 0, 0, 0)

            use_cb = QCheckBox()
            use_cb.setChecked(use)
            toggle = QToggleSwitch()
            toggle.setChecked(large_is_error)  # off = ascending (small -> error)

            row_layout.addWidget(QLabel(feature.display_name))
            row_layout.addStretch()
            row_layout.addWidget(use_cb)
            row_layout.addWidget(QLabel("small→err"))
            row_layout.addWidget(toggle)
            row_layout.addWidget(QLabel("large→err"))
            row.setLayout(row_layout)
            self._feature_table_layout.addWidget(row)
            self._feature_rows.append((col, use_cb, toggle))

    def _set_settings_enabled(self, enabled: bool) -> None:
        self._sampler_type_combo.enabled = enabled
        self._apply_button.enabled = enabled and self._tracks is not None
        for _col, use_cb, toggle in self._feature_rows:
            use_cb.setEnabled(enabled)
            toggle.setEnabled(enabled)

    def _make_sampler(self, nxg) -> Optional[EdgeSampler]:
        features_in_graph = set(next(iter(nxg.edges(data=True)))[2])
        sampler_type = self._sampler_type_combo.value
        if sampler_type == "Random":
            return RandomEdgeSampler(nxg, seed=0)
        if sampler_type == "Trajectory":
            return TrajectoryEdgeSampler(nxg, seed=0)
        # toggle OFF = ascending (small values sorted first = likely errors)
        bandit_arms = {
            col: not toggle.isChecked()
            for col, use_cb, toggle in self._feature_rows
            if use_cb.isChecked() and col in features_in_graph
        }
        if not bandit_arms:
            show_info("Select at least one feature as a bandit arm.")
            return None
        return DUCBEdgeSampler(nxg, bandit_arms)

    def _apply_sampler(self) -> None:
        tracks = self._tracks_viewer.tracks
        if tracks is None:
            show_info("Load tracks in napari-track-edit first.")
            return
        nxg = snapshot_solution(tracks)
        if nxg.number_of_edges() == 0:
            show_info("The tracks have no edges to annotate.")
            return
        sampler = self._make_sampler(nxg)
        if sampler is None:
            return

        self._tracks = tracks
        self._original_nxg = nxg
        self._edge_sampler = sampler
        self._edit_log = EditLog(tracks)
        tracks.refresh.connect(self._on_tracks_refresh)
        self._set_settings_enabled(False)
        self._sampler_settings.collapse(animate=False)
        self._precision_panel.clear()
        self._precision_panel.set_estimate_enabled(True)

        # edges edited before the sampler was applied are not worth showing
        edge = sampler.skip_while(self._is_error)
        self._record_skipped(0, sampler.current_index())
        if edge is None:
            self._finish_annotating()
            return
        self._show_edge(edge)
        self._update_buttons()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _is_error(self, edge) -> bool:
        return self._edit_log.reward(edge) == 1.0

    def _record_skipped(self, first: int, last: int) -> None:
        """Record skipped edges in positions first..last as errors."""
        for index in range(first, last + 1):
            if self._edge_sampler.is_skipped(index):
                self._precision_panel.set_error(index, 1, refresh=False)
        self._precision_panel.refresh()

    def _display_next_edge(self) -> None:
        sampler = self._edge_sampler
        index = sampler.current_index()
        reward = self._edit_log.reward(sampler.current())
        sampler.provide_reward(reward)
        self._precision_panel.set_error(index, int(reward))

        if sampler.at_end() or sampler.next() is None:
            self._finish_annotating()
            return
        # edges that were edited while looking at others are not shown
        edge = sampler.skip_while(self._is_error)
        self._record_skipped(index + 1, sampler.current_index())
        if edge is None:
            self._finish_annotating()
            return
        self._show_edge(edge)
        self._update_buttons()

    def _display_previous_edge(self) -> None:
        edge = self._edge_sampler.previous()
        if edge is None:
            return
        self._show_edge(edge)
        self._update_buttons()

    def _update_buttons(self) -> None:
        sampler = self._edge_sampler
        self._previous_button.enabled = not sampler.at_start()
        self._next_button.enabled = True
        self._next_button.text = "Finish" if sampler.at_end() else "Next"

    def _finish_annotating(self) -> None:
        self._previous_button.enabled = False
        self._next_button.enabled = False
        self._remove_edge_layer()
        n_errors = sum(self._precision_panel.errors)
        self._edge_label.setText(
            f"Done: {len(self._precision_panel.errors)} edges, {n_errors} errors"
        )

    # ------------------------------------------------------------------
    # Display of the presented edge
    # ------------------------------------------------------------------

    def _node_loc(self, node: int) -> np.ndarray:
        """Location of a node as ``[t, *spatial]``. Also works for deleted nodes."""
        tracks = self._tracks
        return np.array([tracks.get_time(node), *tracks.get_position(node)], dtype=float)

    def _spatial_scale(self):
        scale = self._tracks.scale
        return None if scale is None else list(scale[1:])

    def _show_edge(self, edge) -> None:
        src, tgt = edge
        src_loc, tgt_loc = self._node_loc(src), self._node_loc(tgt)
        self._update_edge_layer(src_loc, tgt_loc)
        self._update_edge_label()

        # select the endpoints, so editing shortcuts apply to the edge straight away
        solution = self._tracks.graph_solution
        if solution.has_node(src) and solution.has_node(tgt):
            self._tracks_viewer.selected_nodes.add_list([src, tgt])

        scale = self._spatial_scale() or np.ones(len(src_loc) - 1)
        if len(src_loc) == 4:
            self._setup_thick_slicing(src_loc, tgt_loc, scale)
        self._viewer.camera.center = np.multiply(
            get_region_center(src_loc[1:], tgt_loc[1:]), scale
        )
        self._viewer.camera.zoom = compute_zoom_for_two_points(
            self._viewer, src_loc, tgt_loc, scale, padding=50
        )
        if len(src_loc) == self._viewer.dims.ndim:
            self._viewer.dims.current_step = tuple(int(round(v)) for v in src_loc)

    def _update_edge_layer(self, src_loc, tgt_loc) -> None:
        """Draw the presented edge as an arrow in a layer the user can't edit.

        The layer has no time axis, so the arrow shows in every frame.
        """
        src, tgt = src_loc[1:], tgt_loc[1:]
        data = np.array([[src, tgt - src]])
        if EDGE_VECTOR_NAME in self._viewer.layers:
            self._viewer.layers[EDGE_VECTOR_NAME].data = data
            return
        layer = self._viewer.add_vectors(
            data,
            name=EDGE_VECTOR_NAME,
            edge_width=VECTOR_WIDTH,
            edge_color=VECTOR_COLOR,
            vector_style="arrow",
            scale=self._spatial_scale(),
        )
        layer.editable = False

    def _remove_edge_layer(self) -> None:
        if EDGE_VECTOR_NAME in self._viewer.layers:
            self._viewer.layers.remove(EDGE_VECTOR_NAME)

    def _setup_thick_slicing(self, src_loc, tgt_loc, scale) -> None:
        """Make both endpoints of the arrow visible in a 3D + time viewer.

        The thickness needs to be twice the scaled z distance between the
        endpoints so that either one in the middle of the slice still shows the
        other.
        """
        required_z_thickness = 2 * (np.abs(src_loc[1] - tgt_loc[1]) + 1) * scale[0]
        self._viewer.dims.thickness = (1, required_z_thickness, 1, 1)
        self._viewer.layers[EDGE_VECTOR_NAME].projection_mode = "ALL"
        for layer in self._viewer.layers:
            if layer.visible and type(layer).__name__ == "Image":
                layer.projection_mode = "NONE"

    def _on_tracks_refresh(self, *_) -> None:
        """Follow edits to the presented edge: its arrow and its status."""
        sampler = self._edge_sampler
        if sampler is None or EDGE_VECTOR_NAME not in self._viewer.layers:
            return
        src, tgt = sampler.current()
        self._update_edge_layer(self._node_loc(src), self._node_loc(tgt))
        self._update_edge_label()

    def _update_edge_label(self) -> None:
        sampler = self._edge_sampler
        src, tgt = sampler.current()
        state = "removed" if self._is_error((src, tgt)) else "unchanged"
        self._edge_label.setText(
            f"Edge {src} → {tgt} ({state}), "
            f"{sampler.current_index() + 1} / {sampler.total_count()}"
        )
