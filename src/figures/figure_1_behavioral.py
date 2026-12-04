from collections.abc import Sequence
from logging import getLogger
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pydantic import BaseModel, Field

from analysis import SimpleAnalysis
from base import PopulationDynamicData
from behavioral import BehavioralData
from configs import get_configs
from figures.figures_base import TrialLabels, get_preprocessed_beh_data
from operations import (
    AverageOverAxis,
    DataOperation,
    FilterDataByTrials,
    LimitDataTime,
    MaximumOverAxis,
)
from plotters import SingleBarPlotter
from repository import BehavioralDataRepository
from utils.plot_utils import save_figure

logger = getLogger(__name__)


class Figure1BehavioralConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    base_path: str = get_configs().BEH_PRP_DATA_BASE_PATH
    ratnums: Sequence[int] | None = (1, 2, 3, 4, 6, 7)
    time_limits: tuple[float, float] = (-0.25, 6)
    remove_badepochs: bool = True
    baseline_normalize: bool = True

    time_window: tuple[float, float] = (0.26, 2)
    window_op: Literal["avg", "max"] = "avg"
    colors: tuple[str, ...] = Field(default=("navy", "royalblue"))

    tag_groups: tuple[tuple[int, ...], ...] = ((3, 4, 5), (2,))
    tag_labels: tuple[str, str] = ("Exploration", "Aversion")

    ylabel: str = "Normalized Probability"
    stat_alternative: Literal["two-sided", "less", "greater"] = "two-sided"
    fig_size: tuple[float, float] = (5.0, 4.0)
    figure_name: str = "figure_1_behavioral"
    dpi: int = 500


def _get_time_window_op(window_op: Literal["avg", "max"]) -> DataOperation:
    if window_op == "avg":
        return AverageOverAxis(axis=-1, ignore_nan=True)
    return MaximumOverAxis(axis=-1, ignore_nan=True)


def _load_condition_bar_data(
    beh_data: PopulationDynamicData[BehavioralData],
    trlab: TrialLabels,
    time_window: tuple[float, float],
    window_op: Literal["avg", "max"],
) -> tuple[list[PopulationDynamicData[BehavioralData]], Sequence[str]]:
    beh_data_windowed = beh_data.model_copy()
    beh_data_windowed = beh_data_windowed.apply_operation(
        LimitDataTime(time_limits=time_window, axis=-1)
    )

    twin_op = _get_time_window_op(window_op)

    filtered_data: list[PopulationDynamicData[BehavioralData]] = []
    for appetite_idx in range(len(trlab.appetite_labels)):
        filterlab = trlab.get_filters(appetite=appetite_idx)
        result = beh_data_windowed.apply_operations_pipeline(
            [
                FilterDataByTrials(filters=filterlab.filter, axis=0),
                twin_op,
                AverageOverAxis(axis=0, ignore_nan=True),
            ]
        )
        filtered_data.append(result)

    return filtered_data, trlab.appetite_labels


def _compute_pair_pvalue(
    filtered_data: list[PopulationDynamicData[BehavioralData]],
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> float:
    analysis = SimpleAnalysis(pop_data_comp=filtered_data[0], alternative=alternative)
    results = analysis.run(filtered_data[1])
    pvalue = results.pvalues
    if not isinstance(pvalue, float):
        pvalue = pvalue[0]
    return pvalue


def _plot_bar(
    ax: Axes,
    beh_data: PopulationDynamicData[BehavioralData],
    trlab: TrialLabels,
    config: Figure1BehavioralConfig,
    col_idx: int,
    show_ylabel: bool,
) -> Axes:
    filtered_data, labels = _load_condition_bar_data(
        beh_data, trlab, config.time_window, config.window_op
    )

    pvalue = _compute_pair_pvalue(filtered_data, alternative=config.stat_alternative)
    logger.info(
        f"{labels[0]} vs {labels[1]} behavioral p-value in {config.tag_labels[col_idx]}: {pvalue}"
    )

    plot_data = [fd.data for fd in filtered_data]
    bar_plotter = SingleBarPlotter(
        data=plot_data,
        xtlabels=list(labels),
        colors=list(config.colors),
        title=config.tag_labels[col_idx],
        ylabel=config.ylabel if show_ylabel else None,
    )
    bar_plotter.plot(ax)
    bar_plotter.add_pvalues(ax=ax, pairwise_pvals=[(0, 1, pvalue)])
    return ax


def _make_figure(config: Figure1BehavioralConfig) -> tuple[Figure, np.ndarray]:
    n_cols = len(config.tag_groups)
    fig, axes = plt.subplots(
        nrows=1,
        ncols=n_cols,
        sharey=True,
        figsize=config.fig_size,
        constrained_layout=True,
    )
    return fig, np.atleast_1d(axes)


def plot_behavioral_bars(
    fig: Figure,
    axes: np.ndarray,
    config: Figure1BehavioralConfig,
) -> None:
    repo = BehavioralDataRepository(config.base_path)
    trlab = TrialLabels()

    for col_idx, tag_group in enumerate(config.tag_groups):
        beh_data = get_preprocessed_beh_data(
            beh_repo=repo,
            ratnums=config.ratnums,
            time_limits=config.time_limits,
            target_beh_tags=tag_group,
            remove_badepochs=config.remove_badepochs,
            baseline_normalize=config.baseline_normalize,
        )
        _plot_bar(
            ax=axes[col_idx],
            beh_data=beh_data,
            trlab=trlab,
            config=config,
            col_idx=col_idx,
            show_ylabel=col_idx == 0,
        )


def generate_figure_1_behavioral(
    config: Figure1BehavioralConfig | None = None,
    save: bool = True,
) -> Figure:
    if config is None:
        config = Figure1BehavioralConfig()

    fig, axes = _make_figure(config)
    plot_behavioral_bars(fig, axes, config)

    if save:
        save_figure(
            fig,
            figure_name=config.figure_name,
            base_path=Path(get_configs().FIGURES_BASE_PATH),
            dpi=config.dpi,
            open_in_system=True,
        )

    return fig


if __name__ == "__main__":
    generate_figure_1_behavioral()
