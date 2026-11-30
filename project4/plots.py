"""Figure style and chart helpers for the Project 4 results (static PNGs for the README and slides).

Colour rules used here:
* ordered series (acceptance p, batch size) take one hue, light to dark;
* unordered series (kinds of cost, hardware) take the fixed categorical order;
* text is always ink, never the series colour; identity comes from a legend plus
  a direct label at the end of each line.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # blue, orange, aqua, yellow (fixed order)
ORDINAL = {
    2: ["#86b6ef", "#1c5cab"],
    3: ["#86b6ef", "#2a78d6", "#104281"],
    4: ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
}

plt.rcParams.update({
    # DejaVu Sans ships with matplotlib, so the figures look the same on every machine.
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "text.color": INK,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})


def slide_style(size: float):
    """Settings for a figure saved at the size it is shown on a slide: ``size`` pt type, white ground."""
    return plt.rc_context({"font.size": size, "figure.facecolor": "white", "axes.facecolor": "white",
                           "savefig.facecolor": "white"})


def new_figure(columns: int = 1, *, width: float = 8.0, height: float = 4.4, sharey: bool = True):
    figure, axes = plt.subplots(1, columns, figsize=(width, height), sharey=sharey, squeeze=False)
    return figure, list(axes[0])


def style_axes(ax, *, title: str = "", xlabel: str = "", ylabel: str = "", title_size: float = 11) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)
    if title:
        ax.set_title(title, loc="left", fontsize=title_size, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def category_axis(ax, values: Sequence[float], *, log2: bool = False,
                  labelled: Optional[Sequence[float]] = None) -> None:
    """Put ticks exactly on the sampled x values (batch sizes, guess counts).

    ``labelled`` limits the tick labels to some of the values, for axes where
    neighbouring labels would collide; every value keeps its tick mark.
    """
    if log2:
        ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(list(values)))
    ax.xaxis.set_minor_locator(NullLocator())
    shown = set(values if labelled is None else labelled)
    ax.set_xticklabels([f"{value:g}" if value in shown else "" for value in values])


def reference_line(ax, y: float, label: str = "", *, on_top: bool = False, size: float = 8.5,
                   label_color: str = INK_MUTED) -> None:
    """A dashed reference level. ``on_top`` draws it over the marks (for bar charts)."""
    ax.axhline(y, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=5 if on_top else 1)
    if label:
        ax.annotate(label, xy=(0.0, y), xycoords=("axes fraction", "data"), xytext=(4, 3),
                    textcoords="offset points", fontsize=size, color=label_color, va="bottom", ha="left")


def lines(ax, x: Sequence[float], series: Dict[str, Sequence[float]], colors: Sequence[str], *,
          direct_labels: bool = True, highlight: Optional[Dict[str, int]] = None,
          label_size: float = 8.5) -> None:
    """Draw one line per series, with a legend entry and a direct label at its right end.

    ``highlight`` maps a series name to the index of one point to ring (for example its maximum).
    """
    ends = []
    for (name, values), color in zip(series.items(), colors):
        ax.plot(x, values, color=color, linewidth=2.0, marker="o", markersize=6.5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=name, zorder=3)
        if highlight and name in highlight:
            index = highlight[name]
            ax.plot([x[index]], [values[index]], marker="o", markersize=12, markerfacecolor="none",
                    markeredgecolor=INK, markeredgewidth=1.2, linestyle="none", zorder=4)
        ends.append((values[-1], name))
    if direct_labels:
        _label_line_ends(ax, x[-1], ends, label_size)


def _label_line_ends(ax, x_end: float, ends: List[tuple], size: float = 8.5) -> None:
    """Direct labels right of the last point, nudged apart so they never overlap."""
    low, high = ax.get_ylim()
    min_gap = 0.055 * (high - low) * (size / 8.5)
    placed: List[float] = []
    for value, name in sorted(ends):
        y = value if not placed else max(value, placed[-1] + min_gap)
        placed.append(y)
        ax.annotate(name, xy=(x_end, y), xytext=(9, 0), textcoords="offset points", xycoords="data",
                    fontsize=size, color=INK_SECONDARY, va="center", ha="left", annotation_clip=False)


def legend(figure_or_ax, *, title: Optional[str] = None, columns: Optional[int] = None, size: float = 8.5,
           extra: Sequence = (), **kwargs) -> None:
    """Legend of the plotted series; ``extra`` appends handles that explain a mark (their label is used)."""
    handles, labels = (figure_or_ax.get_legend_handles_labels()
                       if hasattr(figure_or_ax, "get_legend_handles_labels")
                       else figure_or_ax.axes[0].get_legend_handles_labels())
    handles = list(handles) + list(extra)
    labels = list(labels) + [handle.get_label() for handle in extra]
    figure_or_ax.legend(handles, labels, title=title, ncols=columns or len(labels), fontsize=size,
                        title_fontsize=size, labelcolor=INK_SECONDARY, handlelength=1.8, columnspacing=1.4,
                        **kwargs)


def ring_handle(label: str):
    """Legend handle for the ring that ``lines`` draws around a highlighted point."""
    return plt.Line2D([], [], marker="o", markersize=12, markerfacecolor="none", markeredgecolor=INK,
                      markeredgewidth=1.2, linestyle="none", label=label)


def save(figure, path: str, *, right_margin: float = 0.88, top: float = 0.93) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    figure.tight_layout(rect=(0.0, 0.0, right_margin, top))
    figure.savefig(path, dpi=200)
    plt.close(figure)
