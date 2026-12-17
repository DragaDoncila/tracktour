"""Precision estimate panel of the TrackEditAnnotator."""

from collections.abc import Callable
from typing import Optional

import matplotlib.style as mplstyle
import numpy as np
from magicgui.widgets import PushButton
from napari_matplotlib.base import BaseNapariMPLWidget
from qtpy.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .samplers import DUCBEdgeSampler, EdgeSampler


class _PrecisionPlot(BaseNapariMPLWidget):
    """Precision plot themed to match napari."""

    def __init__(self, napari_viewer):
        super().__init__(napari_viewer)
        self.figure.set_layout_engine("none")
        self.toolbar.setVisible(False)
        self.setMaximumHeight(238)
        self.add_single_axes()

        with mplstyle.context(self.napari_theme_style_sheet):
            self.axes.set_xlabel("Annotation step")
            self.axes.set_ylabel("Precision")
            self.axes.set_ylim(-0.05, 1.05)
            (self.rolling_line,) = self.axes.plot(
                [], [], label="Rolling precision (last 100)"
            )
            (self.estimate_line,) = self.axes.plot(
                [], [], linestyle="--", color="red", label="Estimated precision"
            )
            leg = self.axes.legend(
                loc="upper right", ncol=1, fontsize="x-small", frameon=False
            )
            label_color = self.axes.xaxis.label.get_color()
            for text in leg.get_texts():
                text.set_color(label_color)


class PrecisionPanel(QWidget):
    """Collapsible panel with the rolling precision plot and a precision estimate.

    Errors are stored by sampler position, so the panel stays correct when an
    edge is revisited and its error changes.

    Parameters
    ----------
    viewer : napari.viewer.Viewer
        Viewer, used to theme the plot.
    get_sampler : Callable[[], Optional[EdgeSampler]]
        Returns the sampler in use, which decides how precision is estimated.
    """

    def __init__(
        self,
        viewer,
        get_sampler: Callable[[], Optional[EdgeSampler]],
    ):
        from superqt import QCollapsible

        super().__init__()
        self._get_sampler = get_sampler
        self._errors: dict[int, int] = {}

        collapsible = QCollapsible("Precision Estimate")
        collapsible.collapse(animate=False)
        self._plot = _PrecisionPlot(viewer)

        self._estimate_button = PushButton(text="Estimate Precision")
        self._estimate_button.enabled = False
        self._estimate_button.clicked.connect(self.estimate)
        self._label = QLabel("—")
        button_row = QWidget()
        row_layout = QHBoxLayout()
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(self._estimate_button.native)
        row_layout.addWidget(self._label)
        button_row.setLayout(row_layout)

        collapsible.addWidget(self._plot)
        collapsible.addWidget(button_row)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(collapsible)
        self.setLayout(layout)

    @property
    def errors(self) -> list[int]:
        """Error indicators (1 = error, 0 = correct) in sampler order."""
        return [self._errors[i] for i in sorted(self._errors)]

    def set_error(self, index: int, error: int, refresh: bool = True) -> None:
        """Record the error indicator of the edge at sampler position ``index``."""
        self._errors[index] = int(error)
        if refresh:
            self.refresh()

    def clear(self) -> None:
        self._errors.clear()
        self._plot.rolling_line.set_data([], [])
        self._plot.estimate_line.set_data([], [])
        self._label.setText("—")
        self._plot.canvas.draw_idle()

    def set_estimate_enabled(self, enabled: bool) -> None:
        self._estimate_button.enabled = enabled

    def refresh(self) -> None:
        """Redraw the rolling precision."""
        from .precision import rolling_error_rate

        rates = rolling_error_rate(self.errors)
        if len(rates) == 0:
            return
        self._plot.rolling_line.set_data(np.arange(len(rates)), 1.0 - rates)
        self._plot.axes.relim()
        self._plot.axes.autoscale_view(scaley=False)
        self._plot.canvas.draw_idle()

    def estimate(self) -> None:
        """Estimate the precision of the whole solution from the errors so far."""
        errors = self.errors
        if not errors:
            self._label.setText("No annotations yet")
            return
        sampler = self._get_sampler()

        if isinstance(sampler, DUCBEdgeSampler):
            from .precision import (
                _h,
                estimate_precision_ducb,
                get_precision_estimate_at_end,
            )

            n = sampler.total_count()
            c, p = estimate_precision_ducb(errors, n)
            if c is None:
                self._label.setText("Fit failed")
                return
            precision = get_precision_estimate_at_end(n, n, c, p)
            self._label.setText(f"Est. Precision: {precision:.3f}")
            t_arr = np.arange(1, len(errors) + 1, dtype=float)
            self._plot.estimate_line.set_data(t_arr - 1, _h(t_arr, n, c, p))
        else:
            from .precision import estimate_precision_simple

            precision = estimate_precision_simple(errors)
            if precision is None:
                self._label.setText("No annotations yet")
                return
            self._label.setText(f"{precision:.3f}")
            self._plot.estimate_line.set_data([0, len(errors) - 1], [precision] * 2)

        self._plot.canvas.draw_idle()
