import os
import platform
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure

from configs import get_configs

CONFIGS = get_configs()


def plot_shady(
    x: np.ndarray,
    y_center: np.ndarray,
    y_error: np.ndarray,
    line_width: float = 2,
    color: str | None = None,
    fill_alpha: float = 0.3,
    label: str | None = None,
    ax: Axes | None = None,
) -> None:
    ax = plt.gca() if ax is None else ax
    lower_bound = np.subtract(y_center, y_error)
    upper_bound = np.add(y_center, y_error)

    plt.gca().spines[["top", "right"]].set_visible(False)
    if color is not None:
        ax.plot(x, y_center, lw=line_width, label=label, color=color)
        ax.fill_between(x, lower_bound, upper_bound, alpha=fill_alpha, color=color)
    else:
        ax.plot(x, y_center, lw=line_width, label=label)
        ax.fill_between(x, lower_bound, upper_bound, alpha=fill_alpha)


def plot_tpoint_dashed_line(x: float, ax: Axes | None = None) -> Axes:
    ax = plt.gca() if ax is None else ax
    ax.axvline(
        x, linestyle="--", lw=CONFIGS.DASHEDLINE_LW, color=CONFIGS.DASHEDLINE_COLOR
    )
    return ax


def plot_stim_onset(
    ax: Axes | None = None,
    lw: float = CONFIGS.STIM_ONSET_LW,
    color: str = CONFIGS.STIM_ONSET_COLOR,
) -> Axes:
    ax = plt.gca() if ax is None else ax
    ax.axvline(0, linestyle="--", lw=lw, color=color)
    return ax


def plot_highlight_intime(twin: tuple[float, float], ax: Axes | None = None) -> Axes:
    ax = plt.gca() if ax is None else ax
    x0, x1 = sorted(twin)

    ax.axvspan(
        x0,
        x1,
        ymin=0,
        ymax=1,
        facecolor=CONFIGS.HIGHLIGHT_COLOR,
        alpha=CONFIGS.HIGHLIGHT_ALPHA,
        edgecolor="none",
        zorder=0,
    )

    return ax


def plot_mesh_colorbar(
    mesh: QuadMesh,
    fig: Figure,
    ax: np.ndarray | Axes | None = None,
    parent_axes: list[Axes] | None = None,
    location: str = "right",
    shrink: float = 1,
    pad: float = 0,
    ticks_pos: Literal["left", "right"] | None = None,
    label: str | None = None,
    label_loc: str = "center",
    **kwargs,
) -> tuple[Figure, Axes | np.ndarray]:
    if parent_axes is not None:
        parent: Any = parent_axes
        if ax is not None:
            if isinstance(ax, np.ndarray):
                for a in ax:
                    cast(Axes, a).set_visible(False)
            else:
                ax.set_visible(False)
    else:
        ax = plt.gca() if ax is None else ax
        parent = ax
        if isinstance(parent, np.ndarray):
            for a in parent:
                cast(Axes, a).set_visible(False)
        else:
            parent.set_visible(False)
    cbar = fig.colorbar(
        mesh,
        ax=parent,
        location=location,
        shrink=shrink,
        pad=pad,
        use_gridspec=True,
        **kwargs,
    )
    if ticks_pos is not None:
        cbar.ax.yaxis.set_ticks_position(ticks_pos)
        cbar.ax.yaxis.set_label_position(ticks_pos)

    if label is not None:
        cbar.set_label(label, loc=label_loc)

    return fig, ax if ax is not None else fig.axes[-1]


def plot_bar(
    data: np.ndarray,
    yerr: np.ndarray | None,
    x: np.ndarray | None = None,
    columns_offset: float = 0,
    xtlabels: str | Sequence[str] | None = None,
    ylabel: str | None = None,
    bar_width: float = 0.75,
    colors: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    capsize: float = 2.0,
    ax: Axes | None = None,
) -> Axes:
    ax = plt.gca() if ax is None else ax
    ax.spines[["right", "top"]].set_visible(False)

    positions = x if x is not None else np.arange(data.shape[0]) + columns_offset
    capsize_plt = capsize if yerr is not None else None

    ax.bar(
        positions,
        height=data,
        yerr=yerr,
        width=bar_width,
        color=colors,
        label=labels,
        capsize=capsize_plt,
    )
    ax.set_xticks(positions)
    ax.set_ylabel(ylabel if ylabel is not None else "")

    if xtlabels is not None:
        if isinstance(xtlabels, str):
            xtlabels = [xtlabels]
        if len(xtlabels) != len(positions):
            raise ValueError(
                "The number of xtlabels must be equal to the number of data columns"
            )
        ax.set_xticklabels(xtlabels)
    else:
        # ax.set_xticklabels([])
        pass

    return ax


def put_text(
    x: float,
    y: float,
    text: str,
    fontsize: int | None = None,
    ax: Axes | None = None,
):
    ax = plt.gca() if ax is None else ax
    ax.text(x, y, text, horizontalalignment="center", fontsize=fontsize)


def add_significance_line(
    x_start: float,
    x_end: float,
    y_base: float,
    bar_height: float,
    text_height: float,
    label: str,
    line_width: float = 1.5,
    color: str = "k",
    font_size: float | None = None,
    ax: Axes | None = None,
) -> None:
    if ax is None:
        ax = plt.gca()

    if x_start >= x_end:
        raise ValueError(f"x_start ({x_start}) must be less than x_end ({x_end})")

    if bar_height < 0:
        raise ValueError(f"bar_height ({bar_height}) must be positive")

    if text_height < 0:
        raise ValueError(f"text_height ({text_height}) must be non-negative")

    ax.plot(
        [x_start, x_start, x_end, x_end],
        [y_base, y_base + bar_height, y_base + bar_height, y_base],
        lw=line_width,
        c=color,
    )

    if font_size is not None:
        if font_size <= 0:
            raise ValueError(f"font_size ({font_size}) must be positive")
        ax.text(
            (x_start + x_end) * 0.5,
            y_base + text_height,
            label,
            ha="center",
            va="bottom",
            color=color,
            fontsize=font_size,
        )
    else:
        ax.text(
            (x_start + x_end) * 0.5,
            y_base + text_height,
            label,
            ha="center",
            va="bottom",
            color=color,
        )


def plot_correlation(
    x_data: np.ndarray,
    y_data: np.ndarray,
    ax: Axes | None = None,
    scatter_kwargs: dict[str, Any] | None = None,
    regline_kwargs: dict[str, Any] | None = None,
) -> tuple[Axes, tuple[float, float]]:

    if scatter_kwargs is None:
        scatter_kwargs = {}
    if regline_kwargs is None:
        regline_kwargs = {}
    if not isinstance(x_data, np.ndarray) or not isinstance(y_data, np.ndarray):
        raise TypeError("x_data and y_data must be numpy arrays")
    if x_data.ndim != 1 or y_data.ndim != 1:
        raise ValueError("x_data and y_data must be 1D arrays")
    if len(x_data) != len(y_data):
        raise ValueError("x_data and y_data must have the same length")
    if len(x_data) < 2:
        raise ValueError("At least two points required for regression")

    ax = ax if ax else plt.gca()
    ax.spines[["top", "right"]].set_visible(False)

    finite_mask = np.isfinite(x_data) & np.isfinite(y_data)
    if not np.all(finite_mask):
        x_clean = x_data[finite_mask]
        y_clean = y_data[finite_mask]
        if len(x_clean) < 2:
            raise ValueError("Less than two finite points after removing NaNs/infs")
    else:
        x_clean, y_clean = x_data, y_data

    x_clean = x_clean.astype(np.float64)
    y_clean = y_clean.astype(np.float64)

    regression_slope, regression_intercept = np.polyfit(x_clean, y_clean, 1)
    regression_line = regression_slope * x_clean + regression_intercept

    if ax is None:
        _, ax = plt.subplots()

    ax.scatter(x_clean, y_clean, **scatter_kwargs)
    ax.plot(x_clean, regression_line, **regline_kwargs)

    return ax, (regression_slope, regression_intercept)


def plot_boxplot(
    data: list[np.ndarray],
    positions: np.ndarray | None = None,
    box_width: float = 0.5,
    colors: list[str] | None = None,
    edgecolor: str = "k",
    box_linewidth: float = 1.5,
    median_linewidth: float = 2,
    median_color: str = "royalblue",
    cap_linewidth: float = 1.5,
    whisker_linewidth: float = 1.5,
    showmeans: bool = True,
    mean_marker: str = "D",
    mean_color: str = "k",
    mean_size: float = 4,
    show_subjects: bool = False,
    subject_color: str = "gray",
    subject_alpha: float = 0.5,
    subject_size: float = 3,
    subject_jitter: float = 0.05,
    xtlabels: list[str] | None = None,
    ylabel: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    ax = plt.gca() if ax is None else ax
    ax.spines[["right", "top"]].set_visible(False)

    positions = (
        positions if positions is not None else np.arange(len(data), dtype=float)
    )

    if colors is None:
        colors = ["white"] * len(data)

    bp = ax.boxplot(
        data,
        positions=positions,
        vert=True,
        widths=box_width,
        zorder=1,
        patch_artist=True,
        showmeans=showmeans,
        meanprops={
            "marker": mean_marker,
            "markerfacecolor": mean_color,
            "markeredgecolor": mean_color,
            "markersize": mean_size,
            "zorder": 4,
        },
    )

    for i, box in enumerate(bp["boxes"]):
        box.set(color=edgecolor, linewidth=box_linewidth)
        if i < len(colors):
            box.set_facecolor(colors[i])

    for median in bp["medians"]:
        median.set(linewidth=median_linewidth, color=median_color, zorder=2)

    for cap in bp["caps"]:
        cap.set(linewidth=cap_linewidth)

    for whisker in bp["whiskers"]:
        whisker.set(linewidth=whisker_linewidth)

    if show_subjects:
        for i, pos in enumerate(positions):
            if i < len(data):
                values = data[i]
                jitter = np.random.default_rng().uniform(
                    -subject_jitter, subject_jitter, len(values)
                )
                ax.scatter(
                    np.full_like(values, pos, dtype=float) + jitter,
                    values,
                    alpha=subject_alpha,
                    s=subject_size,
                    c=subject_color,
                    zorder=3,
                )

    ax.set_xticks(positions)
    if xtlabels is not None:
        ax.set_xticklabels(xtlabels)
    ax.set_ylabel(ylabel if ylabel is not None else "")

    return ax


def save_figure(
    fig: Figure,
    figure_name: str = "figure",
    base_path: Path | str = CONFIGS.FIGURES_BASE_PATH,
    dpi: int | None = None,
    open_in_system: bool = False,
) -> None:
    save_path = Path(base_path)
    save_path.mkdir(parents=True, exist_ok=True)
    save_path = str(save_path / figure_name)

    fig.savefig(f"{save_path}.png", dpi=dpi)
    fig.savefig(f"{save_path}.svg", dpi=dpi)

    if not open_in_system and get_configs().LOG_LEVEL != "DEBUG":
        return
    if platform.system() == "Darwin":
        subprocess.Popen(["open", f"{save_path}.png"])
    elif platform.system() == "Windows":
        os.startfile(f"{save_path}.png")  # type: ignore[attr-defined]
    else:
        subprocess.Popen(
            ["xdg-open", f"{save_path}.png"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
