from logging import getLogger
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from pydantic import BaseModel, Field, model_validator

from analysis import SimpleAnalysis
from base import PopulationData, PopulationDynamicData
from configs import get_configs
from features.pac import PacModel
from figures.figures_base import (
    TrialLabels,
    get_pac_full_by_chans_freqs_intime,
    get_pac_intime_by_chans,
    make_figure,
)
from operations import (
    ApplyMovingAverage,
    AverageOverAxis,
    BaselineNormalize,
    DataOperation,
    FilterDataByTrials,
    LimitDataTime,
    MaximumOverAxis,
    remove_bad_epochs_in_population,
)
from plotters import (
    ComparisonIntimePlotter,
    SingleBarPlotter,
)
from utils.plot_utils import save_figure

TimeWindow = tuple[float, float]
ChannelPair = tuple[int, int]
GridSlice = tuple[slice, slice]
PacPopulation = PopulationData[PacModel] | PopulationDynamicData[PacModel]

logger = getLogger(__name__)


class Figure4Config(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    base_path: str = get_configs().PAC_DATA_BASE_PATH
    route: str = "."
    baseline_norm: bool = True
    remove_badepochs: bool = True

    fph_intime: tuple[float, float] = (3, 5)
    famp_intime: tuple[float, float] = (40, 65)
    tlim_intime: TimeWindow = (-0.25, 6)
    tlim_intime_repr: TimeWindow = (-0.25, 1.5)
    twin_comp: tuple[TimeWindow, TimeWindow] = (
        (0.5, 6.0),
        (0.1, 0.6),
    )
    across_twin_op: tuple[Literal["avg", "max"], Literal["avg", "max"]] = ("avg", "max")

    ma_ord: int = 1
    ma_kernel: Literal["filtfilt", "filt"] = "filt"
    colors: tuple[list[str], list[str]] = Field(
        default_factory=lambda: (
            get_configs().INTIME_COMP_COLORS_1,
            get_configs().INTIME_COMP_COLORS_2,
        )
    )

    chans_intime: list[ChannelPair] = Field(
        default_factory=lambda: [(0, 0), (1, 0), (2, 0)]
    )
    pac_intime_axes: GridSlice = (slice(1, 5), slice(0, 12))

    pac_unit: str = r"$\mathrm{PAC}$"
    pac_norm_unit: str = r"$\mathrm{PAC_{norm}}$"
    time_unit: str = "Time (ms)"

    grid_dimensions: tuple[int, int] = (5, 12)
    fig_grid_coeff: tuple[float, float] = (1.5, 1.5)
    figure_name: str = "figure_4"
    dpi: int = 300

    # TEMP
    use_full_pac: bool = True
    use_matlab_pac: bool = True

    # TEMP
    @model_validator(mode="after")
    def _normalize_base_path_basedon_matlabpac(self):
        if self.use_matlab_pac:
            self.base_path = "data/temp"
        return self


def _intime_preprocessing_pipeline(
    config: Figure4Config,
    include_moving_average: bool = False,
    include_time_lim: bool = True,
) -> list[DataOperation]:
    pipe: list[DataOperation] = []
    if include_time_lim:
        pipe.append(LimitDataTime(time_limits=config.tlim_intime, axis=-1))
    if config.baseline_norm:
        pipe.append(BaselineNormalize(axis=-1))
    if include_moving_average and config.ma_ord > 1:
        pipe.append(
            ApplyMovingAverage(axis=0, order=config.ma_ord, kernel=config.ma_kernel)
        )
    return pipe


def _load_pac_intime(
    config: Figure4Config, chans: ChannelPair
) -> PopulationDynamicData[PacModel]:
    if config.use_full_pac:
        pac = get_pac_full_by_chans_freqs_intime(
            config.base_path,
            route=config.route,
            chans=chans,
            fph_lim=config.fph_intime,
            famp_lim=config.famp_intime,
        )
    else:
        pac = get_pac_intime_by_chans(
            base_path=config.base_path, route=config.route, chans=chans
        )
    if config.remove_badepochs:
        remove_bad_epochs_in_population(pac, axis=0)
    return pac.apply_operations_pipeline(_intime_preprocessing_pipeline(config))


def _average_pac_over_filtered_trials(
    pac: PopulationDynamicData[PacModel],
    trlab: TrialLabels,
    half_idx: int,
    appetite_idx: int | None = None,
) -> PopulationDynamicData[PacModel]:
    filterlab = trlab.get_filters(half=half_idx, appetite=appetite_idx)
    return pac.apply_operations_pipeline(
        [
            FilterDataByTrials(filterlab.filter, axis=0),
            AverageOverAxis(axis=0),
        ]
    )


def _apply_operation_pac_in_time_window(
    pac: PopulationDynamicData[PacModel],
    time_window: TimeWindow,
    op_type: Literal["avg", "max"],
) -> PopulationDynamicData[PacModel]:
    pipe: list[DataOperation] = [LimitDataTime(time_limits=time_window)]

    if op_type == "avg":
        pipe.append(AverageOverAxis(axis=-1))
    else:
        pipe.append(MaximumOverAxis(axis=-1))

    return pac.apply_operations_pipeline(pipe)


def _get_appetite_time_series_and_bars(
    pac: PopulationDynamicData[PacModel],
    trlab: TrialLabels,
    config: Figure4Config,
    half_idx: int,
) -> tuple[list[np.ndarray], list[PopulationDynamicData[PacModel]]]:
    time_series = []
    bars: list[PopulationDynamicData[PacModel]] = []
    for appetite_idx in range(len(trlab.appetite_labels)):
        averaged = _average_pac_over_filtered_trials(
            pac=pac,
            trlab=trlab,
            half_idx=half_idx,
            appetite_idx=appetite_idx,
        )
        time_series.append(averaged.data)
        bars.append(
            _apply_operation_pac_in_time_window(
                averaged,
                config.twin_comp[half_idx],
                op_type=config.across_twin_op[half_idx],
            )
        )
    return time_series, bars


def _analysis_pac_intime_bars(
    pac_bars_pop: list[PopulationDynamicData[PacModel]],
) -> float:
    analyzer = SimpleAnalysis(pop_data_comp=pac_bars_pop[1])
    analysis_result = analyzer.run(pac_bars_pop[0])
    if isinstance(analysis_result.pvalues, np.ndarray):
        pvalue = float(analysis_result.pvalues[0])
    else:
        pvalue = analysis_result.pvalues
    return pvalue


def _twin_to_miliseconds(twin: tuple[float, float]):
    return (twin[0] * 1e3, twin[1] * 1e3)


def plot_pac_intime(fig: Figure, gs: GridSpec, config: Figure4Config):
    axes = (config.pac_intime_axes[0], config.pac_intime_axes[1])
    inner_gs = gs[axes].subgridspec(2, len(config.chans_intime) * 4)

    trlab = TrialLabels()
    intime_axes: list[Axes] = []
    bar_axes: list[Axes] = []
    for col, chans in enumerate(config.chans_intime):
        pac = _load_pac_intime(config, chans)
        channel_names = pac[0].metadata.channels

        for half_idx in range(len(trlab.half_labels)):
            pac_odors, pac_odors_bar = _get_appetite_time_series_and_bars(
                pac=pac,
                trlab=trlab,
                config=config,
                half_idx=half_idx,
            )

            title = (
                r"$\phi_{"
                + channel_names[chans[0]]
                + r"} - A_{"
                + channel_names[chans[1]]
                + r"}$"
                + f" {trlab.half_labels[half_idx]}"
            )

            xlabel = ""
            ylabel = config.pac_norm_unit if config.baseline_norm else config.pac_unit
            if half_idx == len(trlab.half_labels) - 1:
                xlabel = config.time_unit

            ax = fig.add_subplot(inner_gs[half_idx, 4 * col : 4 * col + 3])
            intime_axes.append(ax)
            plotter = ComparisonIntimePlotter(
                data=pac_odors,
                time=pac.time * 1e3,
                xlabel=xlabel,
                ylabel=ylabel,
                time_window=_twin_to_miliseconds(config.twin_comp[half_idx]),
                colors=config.colors[half_idx],
                labels=list(trlab.appetite_labels),
                legend=half_idx == 0,
                title=title,
            )
            plotter.plot(ax)
            ax.set_xlim(*(np.array(config.tlim_intime_repr) * 1e3))

            pac_bars_data = [p.data for p in pac_odors_bar]
            pvalue = _analysis_pac_intime_bars(pac_odors_bar)
            logger.info(
                f"Paired comparison: S+ vs S- "
                f"for PAC in-time {title} - p-value: {pvalue}"
            )

            bar_ax = fig.add_subplot(inner_gs[half_idx, 4 * col + 3])
            bar_axes.append(bar_ax)
            plotter = SingleBarPlotter(
                data=pac_bars_data,
                colors=config.colors[half_idx],
            )
            plotter.plot(bar_ax)
            plotter.add_pvalues(pairwise_pvals=[(0, 1, pvalue)], line_y_offset=0.001)

    if intime_axes:
        ylim = (
            min(ax.get_ylim()[0] for ax in intime_axes),
            max(ax.get_ylim()[1] for ax in intime_axes),
        )
        for ax in intime_axes:
            ax.set_ylim(ylim)
    if bar_axes:
        ylim = (
            min(ax.get_ylim()[0] for ax in bar_axes),
            max(ax.get_ylim()[1] for ax in bar_axes),
        )
        for ax in bar_axes:
            ax.set_ylim(ylim)


def generate_figure_4(
    config: Figure4Config | None = None,
    open_in_system: bool = False,
    save: bool = True,
) -> Figure:
    if config is None:
        config = Figure4Config()
    fig, gs = make_figure(
        grid_dimensions=config.grid_dimensions, fig_grid_coeff=config.fig_grid_coeff
    )
    plot_pac_intime(fig, gs, config)
    if save:
        save_figure(
            fig,
            figure_name=config.figure_name,
            dpi=config.dpi,
            open_in_system=open_in_system,
        )
    return fig


if __name__ == "__main__":
    generate_figure_4(open_in_system=True)
