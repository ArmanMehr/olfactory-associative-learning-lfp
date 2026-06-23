from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Optional, Self, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from pydantic import BaseModel, Field

from configs import get_configs
from utils.plot_utils import (
    add_significance_line,
    plot_bar,
    plot_boxplot,
    plot_correlation,
    plot_highlight_intime,
    plot_mesh_colorbar,
    plot_shady,
    plot_stim_onset,
    plot_tpoint_dashed_line,
    put_text,
)
from utils.slice_utils import calc_mean_sem
from utils.stat_utils import get_pval_symbol

CONFIGS = get_configs()


@dataclass(frozen=True)
class AnnotationLayout:
    y_step: float
    zero_y_offset: float
    line_y_offset: float
    line_height: float
    text_height: float
    line_spacing: float


class Plotter(BaseModel, ABC):
    model_config = {"arbitrary_types_allowed": True}
    pyplot_kwargs: dict[str, Any] = Field(default_factory=dict)

    @abstractmethod
    def plot(self, ax: Optional[Axes] = None) -> Axes:
        return ax if ax is not None else plt.gca()


class DataPlotter(Plotter):
    data: list[np.ndarray] = Field(default_factory=list)
    xlabel: str | None = None
    ylabel: str | None = None
    title: str | None = None

    def plot(self, ax: Optional[Axes] = None) -> Axes:
        ax = super().plot(ax)
        if self.xlabel:
            ax.set_xlabel(self.xlabel)
        if self.ylabel:
            ax.set_ylabel(self.ylabel)
        if self.title:
            ax.set_title(self.title)
        return ax

    def clear_data(self) -> Self:
        self.data = []
        return self


class DynamicPlotter(DataPlotter, ABC):
    time: np.ndarray = Field(default_factory=lambda: np.array([]))

    def clear_data(self) -> Self:
        super().clear_data()
        self.time = np.array([])
        return self


class ComparisonPlotter(DataPlotter):
    labels: list[str] = Field(default_factory=list)
    colors: Optional[list[str]] = None
    legend: bool = False
    legend_fontsize: Optional[float] = None


class ComparisonIntimePlotter(ComparisonPlotter, DynamicPlotter):
    time_window: tuple[float, float] | None = None
    stim_onset: bool = True

    def plot(self, ax: Optional[Axes] = None) -> Axes:
        ax = super().plot(ax)
        if not self.data:
            return ax
        if self.time.size == 0:
            raise ValueError("time array is empty")

        for i, data in enumerate(self.data):
            if data.ndim != 2 or data.shape[1] != len(self.time):
                raise ValueError(
                    f"Data shape {data.shape} incompatible with time length {len(self.time)}"
                )
            avg, sem = calc_mean_sem(data)
            plot_shady(
                self.time,
                avg,
                sem,
                ax=ax,
                color=self.colors[i] if self.colors and i < len(self.colors) else None,
                label=self.labels[i] if self.labels and i < len(self.labels) else None,
                **self.pyplot_kwargs,
            )

        if self.stim_onset:
            plot_stim_onset(ax=ax)
        if self.labels and self.legend:
            ax.legend(frameon=False, fontsize=self.legend_fontsize)
        if self.time_window is not None:
            t0, t1 = self.time_window[0], self.time_window[-1]
            if t0 == t1:
                plot_tpoint_dashed_line(t0, ax=ax)
            else:
                plot_highlight_intime((t0, t1), ax=ax)
        return ax


class ColorbarPlotter(Plotter):
    mesh: QuadMesh
    fig: Figure
    location: Literal["left", "top", "right", "bottom"] = "right"
    ticks_pos: Optional[Literal["left", "right"]] = None
    shrink: float = 1.0
    pad: float = 0
    label: str | None = None
    label_loc: str = "center"
    parent_axes: list[Axes] | None = None

    def plot(self, ax: Optional[Axes | np.ndarray] = None) -> None:  # type: ignore
        if getattr(self, "mesh", None) is None:
            raise ValueError("mesh attribute must be set before plotting")
        plot_mesh_colorbar(
            self.mesh,
            fig=self.fig,
            ax=ax,
            parent_axes=self.parent_axes,
            location=self.location,
            shrink=self.shrink,
            pad=self.pad,
            ticks_pos=self.ticks_pos,
            label=self.label,
            label_loc=self.label_loc,
        )


class MeshPlotter(DataPlotter, ABC):
    xvec: np.ndarray
    yvec: np.ndarray
    cmap: str = Field(default_factory=lambda: CONFIGS.COLORMAP)
    vmin: float | None = None
    vmax: float | None = None
    shading: Optional[Literal["flat", "nearest", "gouraud", "auto"]] = None
    rectangle: tuple[tuple[float, float], float, float] | None = None
    colorbar: bool = False
    cbar_location: Literal["left", "top", "right", "bottom"] | None = None
    cbar_shrink: float = 1
    cbar_label: Optional[str] = None
    norm: Optional[Normalize] = None

    _mesh: Optional[QuadMesh] = None
    _colorbar: Optional[Colorbar] = None

    def plot(self, ax: Optional[Axes] = None) -> Axes:
        ax = super().plot(ax)
        data = self.data[0].squeeze()
        if len(self.xvec) != data.shape[1] or len(self.yvec) != data.shape[0]:
            raise ValueError(
                f"xvec length {len(self.xvec)} and yvec length {len(self.yvec)} "
                f"do not match data shape {data.shape}"
            )
        self._mesh = ax.pcolormesh(
            self.xvec,
            self.yvec,
            data,
            cmap=self.cmap,
            vmin=self.vmin,
            vmax=self.vmax,
            shading=self.shading,
            rasterized=True,
            norm=self.norm,
            **self.pyplot_kwargs,
        )
        if self.colorbar:
            self._colorbar = plt.colorbar(
                self._mesh, ax=ax, location=self.cbar_location, shrink=self.cbar_shrink
            )
            if self.cbar_label:
                self._colorbar.set_label(self.cbar_label)
        self._plot_rectangle(ax)
        return ax

    def _plot_rectangle(self, ax: Axes) -> Axes:
        if self.rectangle is None:
            return ax
        rect = Rectangle(
            self.rectangle[0],
            self.rectangle[1],
            self.rectangle[2],
            edgecolor="white",
            facecolor="none",
            linestyle="--",
            linewidth=2,
            alpha=0.75,
        )
        ax.add_patch(rect)
        return ax

    def get_mesh(self) -> QuadMesh:
        if self._mesh is None:
            raise ValueError("First run the plot method to create the mesh.")
        return self._mesh

    def get_colorbar(self) -> Colorbar:
        if self._colorbar is None:
            raise ValueError("First run the plot method to create the mesh.")
        return self._colorbar


class BaseBarPlotter(DataPlotter, ABC):
    correction_coef: int = 1
    yoffset: float = 0

    def add_pvalue_vs_zero(
        self,
        pval: float,
        x: float,
        y: float,
        ax: Optional[Axes] = None,
        fontsize: Optional[int] = None,
    ) -> Axes:
        ax = ax if ax is not None else plt.gca()
        symbol = get_pval_symbol(pval, self.correction_coef)
        put_text(x, y, symbol, fontsize=fontsize, ax=ax)
        return ax

    def _add_pvalue_comparison(
        self,
        pval: float,
        x_start: float,
        x_end: float,
        y_base: float,
        bar_height: float,
        text_height: float,
        ax: Optional[Axes] = None,
        line_width: float = 1.5,
        color: str = "k",
        font_size: Optional[float] = None,
    ) -> Axes:
        ax = ax if ax is not None else plt.gca()
        symbol = get_pval_symbol(pval, self.correction_coef)
        add_significance_line(
            x_start=x_start,
            x_end=x_end,
            y_base=y_base,
            bar_height=bar_height,
            text_height=text_height,
            label=symbol,
            line_width=line_width,
            color=color,
            font_size=font_size,
            ax=ax,
        )
        return ax

    def _get_annotation_step(
        self, mean: np.ndarray, sem: Optional[np.ndarray]
    ) -> float:
        bar_tops = self._get_bar_tops(mean, sem)
        lower = np.minimum(mean - self._get_bar_error(mean, sem), 0)
        upper = np.maximum(bar_tops, 0)
        y_span = float(np.nanmax(upper) - np.nanmin(lower))
        if not np.isfinite(y_span) or y_span == 0:
            y_span = 1.0
        return y_span

    def _get_annotation_layout(
        self,
        mean: np.ndarray,
        sem: Optional[np.ndarray],
        zero_y_offset: Optional[float],
        line_y_offset: Optional[float],
        line_height: Optional[float],
        text_height: Optional[float],
        line_spacing: Optional[float],
    ) -> AnnotationLayout:
        y_step = self._get_annotation_step(mean, sem)
        return AnnotationLayout(
            y_step=y_step,
            zero_y_offset=(
                zero_y_offset if zero_y_offset is not None else 0.03 * y_step
            ),
            line_y_offset=(
                line_y_offset if line_y_offset is not None else 0.08 * y_step
            ),
            line_height=line_height if line_height is not None else 0.02 * y_step,
            text_height=text_height if text_height is not None else 0.025 * y_step,
            line_spacing=line_spacing if line_spacing is not None else 0.05 * y_step,
        )

    def _get_bar_error(self, mean: np.ndarray, sem: Optional[np.ndarray]) -> np.ndarray:
        return np.zeros_like(mean, dtype=float) if sem is None else sem

    def _get_bar_tops(self, mean: np.ndarray, sem: Optional[np.ndarray]) -> np.ndarray:
        return np.maximum(mean + self._get_bar_error(mean, sem), 0) + self.yoffset

    def _add_zero_annotation(
        self,
        pval: float,
        x: float,
        bar_top: float,
        layout: AnnotationLayout,
        ax: Axes,
        fontsize: Optional[int],
    ) -> float:
        y = float(bar_top + layout.zero_y_offset)
        self.add_pvalue_vs_zero(
            pval=pval,
            x=x,
            y=y,
            ax=ax,
            fontsize=fontsize,
        )
        return y

    def _add_comparison_annotation(
        self,
        pval: float,
        x_start: float,
        x_end: float,
        y_base: float,
        layout: AnnotationLayout,
        ax: Axes,
        line_width: float,
        color: str,
        fontsize: Optional[int],
    ) -> float:
        self._add_pvalue_comparison(
            pval=pval,
            x_start=x_start,
            x_end=x_end,
            y_base=y_base,
            bar_height=layout.line_height,
            text_height=layout.text_height,
            ax=ax,
            line_width=line_width,
            color=color,
            font_size=fontsize,
        )
        return y_base + max(layout.line_height, layout.text_height)

    def _get_comparison_y_base(
        self,
        start_bar_top: float,
        end_bar_top: float,
        comparison_index: int,
        layout: AnnotationLayout,
    ) -> float:
        return (
            max(start_bar_top, end_bar_top)
            + layout.line_y_offset
            + comparison_index * layout.line_spacing
        )

    def _ordered_x_pair(self, x_start: float, x_end: float) -> tuple[float, float]:
        if x_start <= x_end:
            return x_start, x_end
        return x_end, x_start

    def _set_annotation_ylim(self, ax: Axes, y: float) -> None:
        bottom, top = ax.get_ylim()
        if y > top:
            ax.set_ylim(bottom, y)


class BaseSingleBarPlotter(BaseBarPlotter, ABC):
    def _validate_bar_index(self, index: int, n_bars: int) -> None:
        if index < 0 or index >= n_bars:
            raise IndexError(f"bar index {index} is out of range")

    def _add_zero_pvalues(
        self,
        pvals_vs_zero: Optional[Sequence[float] | dict[int, float]],
        x_positions: np.ndarray,
        bar_tops: np.ndarray,
        layout: AnnotationLayout,
        ax: Axes,
        fontsize: Optional[int],
        highest_annotation: float,
    ) -> float:
        if pvals_vs_zero is None:
            return highest_annotation

        zero_items = (
            pvals_vs_zero.items()
            if isinstance(pvals_vs_zero, dict)
            else enumerate(pvals_vs_zero)
        )
        for index, pval in zero_items:
            self._validate_bar_index(index, len(x_positions))
            y = self._add_zero_annotation(
                pval=pval,
                x=float(x_positions[index]),
                bar_top=float(bar_tops[index]),
                layout=layout,
                ax=ax,
                fontsize=fontsize,
            )
            highest_annotation = max(highest_annotation, y)

        return highest_annotation

    def _add_pairwise_pvalues(
        self,
        pairwise_pvals: Optional[Sequence[tuple[int, int, float]]],
        x_positions: np.ndarray,
        bar_tops: np.ndarray,
        layout: AnnotationLayout,
        ax: Axes,
        line_width: float,
        color: str,
        fontsize: Optional[int],
        highest_annotation: float,
    ) -> float:
        if pairwise_pvals is None:
            return highest_annotation

        for comparison_index, (start, end, pval) in enumerate(pairwise_pvals):
            self._validate_bar_index(start, len(x_positions))
            self._validate_bar_index(end, len(x_positions))
            x_start, x_end = self._ordered_x_pair(
                float(x_positions[start]), float(x_positions[end])
            )
            y_base = self._get_comparison_y_base(
                float(bar_tops[start]),
                float(bar_tops[end]),
                comparison_index,
                layout,
            )
            highest_annotation = max(
                highest_annotation,
                self._add_comparison_annotation(
                    pval=pval,
                    x_start=x_start,
                    x_end=x_end,
                    y_base=y_base,
                    layout=layout,
                    ax=ax,
                    line_width=line_width,
                    color=color,
                    fontsize=fontsize,
                ),
            )

        return highest_annotation


class SingleBarPlotter(BaseSingleBarPlotter):
    xtlabels: Optional[str | list[str]] = None
    colors: Optional[list[str]] = None
    bar_width: float = 0.75
    capsize: float = 2.0
    sample_axis: int = 1
    ignore_nan: bool = False
    legend: bool = False
    series_labels: Optional[list[str]] = None

    def plot(self, ax: Optional[Axes] = None) -> Axes:
        ax = super().plot(ax)
        mean, sem = self._get_bar_data()
        plot_bar(
            mean,
            sem,
            xtlabels=self.xtlabels,
            ylabel=self.ylabel,
            labels=self.series_labels,
            bar_width=self.bar_width,
            colors=self.colors,
            capsize=self.capsize,
            ax=ax,
        )

        if self.legend and self.series_labels:
            ax.legend(frameon=False)
        return ax

    def add_pvalues(
        self,
        pvals_vs_zero: Optional[Sequence[float] | dict[int, float]] = None,
        pairwise_pvals: Optional[Sequence[tuple[int, int, float]]] = None,
        ax: Optional[Axes] = None,
        zero_y_offset: Optional[float] = None,
        line_y_offset: Optional[float] = None,
        line_height: Optional[float] = None,
        text_height: Optional[float] = None,
        line_spacing: Optional[float] = None,
        line_width: float = 1.5,
        color: str = "k",
        fontsize: Optional[int] = None,
    ) -> Axes:
        ax = ax if ax is not None else plt.gca()
        mean, sem = self._get_bar_data()
        x_positions = np.arange(mean.shape[0], dtype=float)
        layout = self._get_annotation_layout(
            mean,
            sem,
            zero_y_offset,
            line_y_offset,
            line_height,
            text_height,
            line_spacing,
        )
        bar_tops = self._get_bar_tops(mean, sem)
        highest_annotation = float(np.nanmax(bar_tops))

        highest_annotation = self._add_zero_pvalues(
            pvals_vs_zero,
            x_positions,
            bar_tops,
            layout,
            ax,
            fontsize,
            highest_annotation,
        )
        highest_annotation = self._add_pairwise_pvalues(
            pairwise_pvals,
            x_positions,
            bar_tops,
            layout,
            ax,
            line_width,
            color,
            fontsize,
            highest_annotation,
        )

        self._set_annotation_ylim(ax, highest_annotation + 0.05 * layout.y_step)
        return ax

    def _get_bar_data(self) -> tuple[np.ndarray, np.ndarray]:
        data = np.asarray(self.data).squeeze()
        if data.ndim == 0:
            data = np.atleast_1d(data)
        mean, sem = calc_mean_sem(
            data, ignore_nan=self.ignore_nan, axis=self.sample_axis
        )
        if mean.ndim != 1:
            raise ValueError(f"Expected 1D bar data, got shape {mean.shape}")
        return mean, sem


class SingleBoxPlotter(BaseSingleBarPlotter):
    xtlabels: Optional[list[str]] = None
    colors: Optional[list[str]] = None
    box_width: float = 0.5
    edgecolor: str = "k"
    box_linewidth: float = 1.5
    median_linewidth: float = 2
    median_color: str = get_configs().INTIME_COMP_COLORS_1[0]
    cap_linewidth: float = 1.5
    whisker_linewidth: float = 1.5
    showmeans: bool = True
    mean_marker: str = "D"
    mean_color: str = "k"
    mean_size: float = 4
    show_subjects: bool = False
    subject_color: str = "gray"
    subject_alpha: float = 0.5
    subject_size: float = 3
    subject_jitter: float = 0.05
    legend: bool = False
    series_labels: Optional[list[str]] = None

    def plot(self, ax: Optional[Axes] = None) -> Axes:
        ax = super().plot(ax)
        box_data = self._get_box_data()
        plot_boxplot(
            box_data,
            xtlabels=self.xtlabels,
            ylabel=self.ylabel,
            box_width=self.box_width,
            colors=self.colors,
            edgecolor=self.edgecolor,
            box_linewidth=self.box_linewidth,
            median_linewidth=self.median_linewidth,
            median_color=self.median_color,
            cap_linewidth=self.cap_linewidth,
            whisker_linewidth=self.whisker_linewidth,
            showmeans=self.showmeans,
            mean_marker=self.mean_marker,
            mean_color=self.mean_color,
            mean_size=self.mean_size,
            show_subjects=self.show_subjects,
            subject_color=self.subject_color,
            subject_alpha=self.subject_alpha,
            subject_size=self.subject_size,
            subject_jitter=self.subject_jitter,
            ax=ax,
        )
        return ax

    def _get_box_data(self) -> list[np.ndarray]:
        if not self.data:
            raise ValueError("data list cannot be empty")
        return [np.asarray(arr, dtype=float) for arr in self.data]

    def _get_bar_data(self) -> tuple[np.ndarray, np.ndarray]:
        box_data = self._get_box_data()
        max_vals = np.array(
            [np.nanmax(arr) if len(arr) > 0 else 0.0 for arr in box_data]
        )
        return max_vals, np.zeros_like(max_vals)

    def add_pvalues(
        self,
        pvals_vs_zero: Optional[Sequence[float] | dict[int, float]] = None,
        pairwise_pvals: Optional[Sequence[tuple[int, int, float]]] = None,
        ax: Optional[Axes] = None,
        zero_y_offset: Optional[float] = None,
        line_y_offset: Optional[float] = None,
        line_height: Optional[float] = None,
        text_height: Optional[float] = None,
        line_spacing: Optional[float] = None,
        line_width: float = 1.5,
        color: str = "k",
        fontsize: Optional[int] = None,
    ) -> Axes:
        ax = ax if ax is not None else plt.gca()
        box_data = self._get_box_data()
        max_vals = np.array(
            [np.nanmax(arr) if len(arr) > 0 else 0.0 for arr in box_data]
        )
        sem = np.zeros_like(max_vals)
        x_positions = np.arange(len(box_data), dtype=float)
        layout = self._get_annotation_layout(
            max_vals,
            sem,
            zero_y_offset,
            line_y_offset,
            line_height,
            text_height,
            line_spacing,
        )
        bar_tops = self._get_bar_tops(max_vals, sem)
        highest_annotation = float(np.nanmax(bar_tops))

        highest_annotation = self._add_zero_pvalues(
            pvals_vs_zero,
            x_positions,
            bar_tops,
            layout,
            ax,
            fontsize,
            highest_annotation,
        )
        highest_annotation = self._add_pairwise_pvalues(
            pairwise_pvals,
            x_positions,
            bar_tops,
            layout,
            ax,
            line_width,
            color,
            fontsize,
            highest_annotation,
        )

        self._set_annotation_ylim(ax, highest_annotation + 0.05 * layout.y_step)
        return ax


class GroupedBarplotter(BaseBarPlotter):
    xtlabels: Optional[list[str]] = None
    series_labels: list[str] = Field(default_factory=list)
    n_groups: Optional[int] = None
    colors: Optional[list[str]] = None
    labels: Optional[list[str]] = None
    bar_width: float = 1
    bar_gap: float = 0.25
    capsize: float = 2.0
    legend: bool = False
    sample_axis: int = 0
    ignore_nan: bool = False
    group_gap: float = 1

    def plot(self, ax: Optional[Axes] = None) -> Axes:
        ax = super().plot(ax)
        mean, sem = self._get_bar_data()

        n_groups = mean.shape[0]
        n_series = mean.shape[1]

        cluster_width = n_series * self.bar_width + (n_series - 1) * self.bar_gap
        positions = self._get_bar_positions(n_groups, n_series)

        for i in range(n_series):
            color = [self.colors[i]] if self.colors and i < len(self.colors) else None
            label = [self.labels[i]] if self.labels and i < len(self.labels) else None

            plot_bar(
                data=mean[:, i],
                yerr=None if sem is None else sem[:, i],
                x=positions[:, i],
                ylabel=self.ylabel if i == 0 else None,
                bar_width=self.bar_width,
                colors=color,
                labels=label,
                capsize=self.capsize,
                ax=ax,
            )

            if self.series_labels and i < len(self.series_labels):
                ax.containers[-1].set_label(self.series_labels[i])

        tick_positions = positions[:, 0] + (cluster_width - self.bar_width) / 2
        ax.set_xticks(tick_positions)

        if self.xtlabels is not None:
            if len(self.xtlabels) != n_groups:
                raise ValueError(
                    f"xtlabels length {len(self.xtlabels)} != number of groups {n_groups}"
                )
            ax.set_xticklabels(self.xtlabels)
        else:
            ax.set_xticklabels([])

        if self.legend and self.series_labels:
            ax.legend(frameon=False)
        return ax

    def add_pvalues(
        self,
        pvals_vs_zero: Optional[dict[tuple[int, int], float]] = None,
        pairwise_pvals: Optional[
            Sequence[tuple[tuple[int, int], tuple[int, int], float]]
        ] = None,
        ax: Optional[Axes] = None,
        zero_y_offset: Optional[float] = None,
        line_y_offset: Optional[float] = None,
        line_height: Optional[float] = None,
        text_height: Optional[float] = None,
        line_spacing: Optional[float] = None,
        line_width: float = 1.5,
        color: str = "k",
        fontsize: Optional[int] = None,
    ) -> Axes:
        ax = ax if ax is not None else plt.gca()
        mean, sem = self._get_bar_data()
        positions = self._get_bar_positions(mean.shape[0], mean.shape[1])
        layout = self._get_annotation_layout(
            mean,
            sem,
            zero_y_offset,
            line_y_offset,
            line_height,
            text_height,
            line_spacing,
        )
        bar_tops = self._get_bar_tops(mean, sem)
        highest_annotation = float(np.nanmax(bar_tops))

        highest_annotation = self._add_zero_pvalues(
            pvals_vs_zero,
            positions,
            bar_tops,
            layout,
            ax,
            fontsize,
            highest_annotation,
        )
        highest_annotation = self._add_pairwise_pvalues(
            pairwise_pvals,
            positions,
            bar_tops,
            layout,
            ax,
            line_width,
            color,
            fontsize,
            highest_annotation,
        )

        self._set_annotation_ylim(ax, highest_annotation + 0.05 * layout.y_step)
        return ax

    def _add_zero_pvalues(
        self,
        pvals_vs_zero: Optional[dict[tuple[int, int], float]],
        positions: np.ndarray,
        bar_tops: np.ndarray,
        layout: AnnotationLayout,
        ax: Axes,
        fontsize: Optional[int],
        highest_annotation: float,
    ) -> float:
        if pvals_vs_zero is None:
            return highest_annotation

        for index, pval in pvals_vs_zero.items():
            self._validate_bar_index(index, positions.shape)
            y = self._add_zero_annotation(
                pval=pval,
                x=float(positions[index]),
                bar_top=float(bar_tops[index]),
                layout=layout,
                ax=ax,
                fontsize=fontsize,
            )
            highest_annotation = max(highest_annotation, y)

        return highest_annotation

    def _add_pairwise_pvalues(
        self,
        pairwise_pvals: Optional[
            Sequence[tuple[tuple[int, int], tuple[int, int], float]]
        ],
        positions: np.ndarray,
        bar_tops: np.ndarray,
        layout: AnnotationLayout,
        ax: Axes,
        line_width: float,
        color: str,
        fontsize: Optional[int],
        highest_annotation: float,
    ) -> float:
        if pairwise_pvals is None:
            return highest_annotation

        for comparison_index, (start, end, pval) in enumerate(pairwise_pvals):
            self._validate_bar_index(start, positions.shape)
            self._validate_bar_index(end, positions.shape)
            x_start, x_end = self._ordered_x_pair(
                float(positions[start]), float(positions[end])
            )
            y_base = self._get_comparison_y_base(
                float(bar_tops[start]),
                float(bar_tops[end]),
                comparison_index,
                layout,
            )
            highest_annotation = max(
                highest_annotation,
                self._add_comparison_annotation(
                    pval=pval,
                    x_start=x_start,
                    x_end=x_end,
                    y_base=y_base,
                    layout=layout,
                    ax=ax,
                    line_width=line_width,
                    color=color,
                    fontsize=fontsize,
                ),
            )

        return highest_annotation

    def _get_bar_positions(self, n_groups: int, n_series: int) -> np.ndarray:
        cluster_width = n_series * self.bar_width + (n_series - 1) * self.bar_gap
        group_step = cluster_width + self.group_gap
        group_offsets = np.arange(n_groups) * group_step
        series_offsets = np.arange(n_series) * (self.bar_width + self.bar_gap)
        return group_offsets[:, np.newaxis] + series_offsets[np.newaxis, :]

    def _validate_bar_index(
        self, index: tuple[int, int], shape: tuple[int, int]
    ) -> None:
        group_index, series_index = index
        if group_index < 0 or group_index >= shape[0]:
            raise IndexError(f"group index {group_index} is out of range")
        if series_index < 0 or series_index >= shape[1]:
            raise IndexError(f"series index {series_index} is out of range")

    def _get_bar_data(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        if not self.data:
            raise ValueError("data list cannot be empty")

        if self.n_groups is not None:
            element_pergroup = len(self.data) / self.n_groups
            if element_pergroup != int(element_pergroup):
                raise ValueError(
                    f"Cannot split data by {self.n_groups} groups equally."
                )

            data_array = np.asanyarray(self.data).T
            if data_array.ndim != 2:
                raise ValueError(
                    f"Cannot split data by {self.n_groups} groups: Data must be a list of 1D arrays."
                )
            grouped_data = np.array_split(data_array, self.n_groups, axis=1)
        else:
            grouped_data = self.data

        means = []
        sems = []
        series_shapes = []

        for gpdat in grouped_data:
            arr = np.asarray(gpdat)
            if arr.ndim == 0:
                arr = np.atleast_1d(arr)

            mean, sem = calc_mean_sem(
                arr, ignore_nan=self.ignore_nan, axis=self.sample_axis
            )
            if mean.ndim == 0:
                mean = np.atleast_1d(mean)
                sem = np.atleast_1d(sem)

            means.append(mean)
            sems.append(sem)
            series_shapes.append(mean.shape[0])

        if len(set(series_shapes)) != 1:
            raise ValueError(
                f"Inconsistent number of series across groups: {series_shapes}"
            )

        return np.array(means), np.array(sems)


class CorrelationPlotter(DataPlotter):
    scatter_kwargs: dict[str, Any] = {}
    regline_kwargs: dict[str, Any] = {}
    _slope: Optional[float] = None
    _intercept: Optional[float] = None

    def plot(self, ax: Optional[Axes] = None) -> Axes:
        ax = super().plot(ax)

        if len(self.data) != 2:
            raise ValueError("data must contain exactly two arrays: [x, y]")

        x_arr, y_arr = self.data[0], self.data[1]

        ax, (slope, intercept) = plot_correlation(
            x_arr,
            y_arr,
            ax=ax,
            scatter_kwargs=self.scatter_kwargs,
            regline_kwargs=self.regline_kwargs,
        )

        self._slope = slope
        self._intercept = intercept

        return ax
