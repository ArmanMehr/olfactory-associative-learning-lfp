from collections.abc import Sequence
from logging import getLogger
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import ScalarFormatter
from pydantic import BaseModel, Field, model_validator
from scipy.signal import find_peaks

from analysis import (
    CorrelationAnalysis,
    SimpleAnalysis,
    SimpleAnalysisOneSample,
)
from base import PopulationData, PopulationDynamicData
from configs import get_configs
from features.pac import PacModel
from figures.figures_base import (
    TrialLabels,
    get_differential_averaged_pac,
    get_pac_como_by_chan_time,
    get_pac_full_by_chan_time,
    get_pac_full_by_chans_freqs_intime,
    get_pac_intime_by_chans,
    get_td_results,
    make_figure,
)
from operations import (
    ApplyMovingAverage,
    AverageOverAxis,
    BaselineNormalize,
    DataOperation,
    FilterDataByTrials,
    LimitDataTime,
    LimitPacFreq,
    MaximumOverAxis,
    remove_bad_epochs_in_population,
)
from plotters import (
    ColorbarPlotter,
    ComparisonIntimePlotter,
    CorrelationPlotter,
    MeshPlotter,
    SingleBarPlotter,
    SingleBoxPlotter,
)
from utils.calc_utils import moving_average
from utils.plot_utils import save_figure
from utils.stat_utils import calc_paired_pvalue

TimeWindow = tuple[float, float]
ChannelPair = tuple[int, int]
GridSlice = tuple[slice, slice]
PacPopulation = PopulationData[PacModel] | PopulationDynamicData[PacModel]

logger = getLogger(__name__)


class Figure3Config(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    base_path: str = get_configs().PAC_DATA_BASE_PATH
    route: str = "."
    ch_phase: int = 1
    ch_amp: int = 1
    baseline_norm: bool = True
    remove_badepochs: bool = True

    twin_como: list[TimeWindow] = Field(
        default=[(-0.5, 0), (0, 0.5), (0.5, 1.0), (1.0, 1.5)]
    )
    fph_lim: tuple[float, float] = (3, 14)
    famp_lim: tuple[float, float] = (30, 90)

    chans_intime: list[ChannelPair] = [(1, 1), (0, 1), (2, 1)]
    fph_intime: tuple[float, float] = (3, 5)
    famp_intime: tuple[float, float] = (40, 65)
    tlim_intime: TimeWindow = (-0.25, 1.5)
    clim_pac_trtime: tuple[float | None, float | None] = (0.0005, 0.005)
    twin_comp: tuple[TimeWindow, TimeWindow] = (
        (0.75, 1.25),
        (0.25, 0.75),
    )
    across_twin_op: Literal["avg", "max"] = "max"

    ma_ord: int = 6
    ma_kernel: Literal["filtfilt", "filt"] = "filt"
    colors: tuple[list[str], list[str]] = Field(
        default_factory=lambda: (
            get_configs().INTIME_COMP_COLORS_1,
            get_configs().INTIME_COMP_COLORS_2,
        )
    )

    peak_window_range: tuple[int, int] = (1, 4)
    peak_prominence: float = 0
    peak_tlim: TimeWindow = (-0.25, 1.5)

    scatter_marker: str = "o"
    scatter_color: str = "k"
    scatter_width: float = 0.4
    scatter_alpha: float = 0.4

    regline_color: str = get_configs().INTIME_COMP_COLORS_1[1]
    regline_lw: float = 3

    pac_unit: str = r"$\mathrm{PAC}$"
    pac_norm_unit: str = r"$\mathrm{PAC_{norm}}$"
    pac_diff_unit: str = r"$\mathrm{PAC_{diff}}$"
    delta_unit: str = r"$\delta$"
    time_unit: str = "Time (ms)"
    trial_unit: str = "Trial number"
    pac_peaktime_label: str = "PAC peak time (ms)"

    pac_como_axes: GridSlice = (slice(0, 6), slice(0, 4))
    pac_time_trial_axes: GridSlice = (slice(0, 4), slice(4, 6))
    td_time_trial_axes: GridSlice = (slice(0, 4), slice(6, 8))
    pac_overall_intime_axes: GridSlice = (slice(4, 5), slice(4, 6))
    td_intime_axes: GridSlice = (slice(4, 5), slice(6, 8))
    pac_corr_axes: GridSlice = (slice(5, 6), slice(4, 6))
    pac_shift_axes: GridSlice = (slice(5, 6), slice(6, 8))
    pac_intime_axes: GridSlice = (slice(7, 10), slice(0, 8))

    grid_dimensions: tuple[int, int] = (10, 8)
    fig_grid_coeff: tuple[float, float] = (2, 2.25)
    figure_name: str = "figure_3"
    dpi: int = 300

    # TEMP
    use_full_pac: bool = True
    use_matlab_pac: bool = True
    tlim_baseline: TimeWindow = (-0.25, 0)

    # TEMP
    @model_validator(mode="after")
    def _normalize_base_path_basedon_matlabpac(self):
        if self.use_matlab_pac:
            self.base_path = "data/temp"
        return self


def _config_chans(config: Figure3Config) -> ChannelPair:
    return config.ch_phase, config.ch_amp


def _subplot(fig: Figure, gs: GridSpec, axes: GridSlice) -> Axes:
    return fig.add_subplot(gs[axes[0], axes[1]])


def _get_pac_como_source(config: Figure3Config, twin: TimeWindow) -> PacPopulation:
    if config.use_full_pac:
        pac = get_pac_full_by_chan_time(
            base_path=config.base_path,
            route=config.route,
            chans=_config_chans(config),
            tpoint=twin[1],
            baseline_norm=config.baseline_norm,
            tlim_baseline=config.tlim_baseline,
        )
        _validate_full_pac_window(pac, twin)
        return pac

    return get_pac_como_by_chan_time(
        base_path=config.base_path,
        route=config.route,
        chans=_config_chans(config),
        twin=twin,
    )


def _validate_full_pac_window(
    pac: PopulationDynamicData[PacModel], twin: TimeWindow
) -> None:
    if pac[0].config.twin != (twin[1] - twin[0]):
        raise ValueError("The desired window size is not equal to pac time window.")


def _remove_bad_epochs_if_enabled(
    pac: PacPopulation, config: Figure3Config
) -> PacPopulation:
    if config.remove_badepochs:
        remove_bad_epochs_in_population(pac, axis=0)
    return pac


def _intime_preprocessing_pipeline(
    config: Figure3Config,
    include_moving_average: bool = False,
    include_time_lim: bool = True,
    include_baseline_norm: bool = True,
) -> list[DataOperation[PacModel]]:
    pipe: list[DataOperation[PacModel]] = []
    if include_time_lim:
        pipe.append(LimitDataTime(time_limits=config.tlim_intime, axis=-1))
    if include_baseline_norm and config.baseline_norm:
        pipe.append(BaselineNormalize(axis=-1))
    if include_moving_average and config.ma_ord > 1:
        pipe.append(
            ApplyMovingAverage(axis=0, order=config.ma_ord, kernel=config.ma_kernel)
        )
    return pipe


def _load_pac_como(config: Figure3Config, twin: TimeWindow) -> PacPopulation:
    pac = _get_pac_como_source(config, twin)
    pac = pac.apply_operation(LimitPacFreq(fph=config.fph_lim, famp=config.famp_lim))
    return _remove_bad_epochs_if_enabled(pac, config)


def _get_diff_for_half(
    pac: PacPopulation,
    trlab: TrialLabels,
    half_idx: int,
) -> PacPopulation:
    filters = [
        trlab.get_filters(half=half_idx, appetite=appetite_idx).filter
        for appetite_idx in range(len(trlab.appetite_labels))
    ]
    return get_differential_averaged_pac(pac, filters1=filters[0], filters2=filters[1])


def _get_pac_como_diff_bar(pac_diff: PacPopulation, config: Figure3Config):
    pipe: list[DataOperation[PacModel]] = [
        LimitPacFreq(
            fph=config.fph_intime,
            famp=config.famp_intime,
            axis_fph=0,
            axis_famp=1,
            replace=False,
        ),
        AverageOverAxis(axis=(0, 1)),
    ]
    return pac_diff.apply_operations_pipeline(pipe)


def _analysis_pac_como_bars(pac_bars_pop: list[PacPopulation]) -> Sequence[float]:
    analyzer = SimpleAnalysisOneSample(popmean=0)
    pvalues = []
    for pbar in pac_bars_pop:
        analysis_result = analyzer.run(pbar)
        if isinstance(analysis_result.pvalues, np.ndarray):
            pvalues.append(float(analysis_result.pvalues[0]))
        else:
            pvalues.append(analysis_result.pvalues)
    return pvalues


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


def plot_pac_como_barplot_single(
    ax: Axes,
    pac_diffs: list[PacPopulation],
    config: Figure3Config,
    correction_coef: int,
    labels: list[str] | None = None,
) -> None:
    pac_bars_pop = [_get_pac_como_diff_bar(pd, config) for pd in pac_diffs]
    pac_bars_data = [p.data for p in pac_bars_pop]

    plotter = SingleBarPlotter(
        data=pac_bars_data,
        colors=config.colors[0],
        correction_coef=correction_coef,
        xtlabels=labels,
        ylabel=config.pac_diff_unit,
    )
    plotter.plot(ax)

    pvalues = _analysis_pac_como_bars(pac_bars_pop)
    if labels is not None:
        logger.info(
            f"One-sample (vs zero) PAC differential (S+ minus S-) como bars: "
            f"{labels[0]} p={np.min([1, pvalues[0] * correction_coef])}, "
            f"{labels[1]} p={np.min([1, pvalues[1] * correction_coef])}"
        )
    plotter.add_pvalues(pvals_vs_zero=pvalues, line_y_offset=0.001)


def plot_pac_como_single(
    ax: Axes,
    pac_diff: PacPopulation,
    config: Figure3Config,
    clim: tuple[float, float],
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
) -> MeshPlotter:
    averged_como = pac_diff.data.mean(axis=0).T
    fph = pac_diff.pop_data[0].fph
    famp = pac_diff.pop_data[0].famp
    rectangle = (
        (config.fph_intime[0], config.famp_intime[0]),
        config.fph_intime[1] - config.fph_intime[0],
        config.famp_intime[1] - config.famp_intime[0],
    )

    plotter = MeshPlotter(
        xvec=fph,
        yvec=famp,
        data=[averged_como],
        shading="gouraud",
        vmin=clim[0],
        vmax=clim[1],
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        rectangle=rectangle,
    )
    plotter.plot(ax)
    ax.set_xlim(min(fph), max(fph))
    return plotter


def _load_all_twin_diffs(
    config: Figure3Config, trlab: TrialLabels
) -> list[list[PacPopulation]]:
    twin_diffs: list[list[PacPopulation]] = []
    for twin in config.twin_como:
        pac = _load_pac_como(config, twin)
        diffs = [_get_diff_for_half(pac, trlab, h) for h in range(2)]
        twin_diffs.append(diffs)
    return twin_diffs


def _compute_como_clim(
    twin_diffs: list[list[PacPopulation]],
) -> tuple[float, float]:
    vmin, vmax = float("inf"), float("-inf")
    for diffs in twin_diffs:
        for d in diffs:
            data = d.data.mean(axis=0)
            vmin = min(vmin, data.min())
            vmax = max(vmax, data.max())
    vmin = max(vmin, 0)
    return vmin, vmax


def _get_pac_trtime(
    config: Figure3Config,
    include_moving_average: bool = True,
    include_time_lim: bool = True,
    include_baseline_norm: bool = True,
) -> PopulationDynamicData[PacModel]:
    if config.use_full_pac:
        pac = get_pac_full_by_chans_freqs_intime(
            config.base_path,
            route=config.route,
            chans=_config_chans(config),
            fph_lim=config.fph_intime,
            famp_lim=config.famp_intime,
        )
    else:
        pac = get_pac_intime_by_chans(
            base_path=config.base_path, route=config.route, chans=_config_chans(config)
        )
    return pac.apply_operations_pipeline(
        _intime_preprocessing_pipeline(
            config,
            include_moving_average=include_moving_average,
            include_time_lim=include_time_lim,
            include_baseline_norm=include_baseline_norm,
        )
    )


def _load_pac_intime(
    config: Figure3Config, chans: ChannelPair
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
    pac: PopulationDynamicData[PacModel], time_window: TimeWindow, config: Figure3Config
) -> PopulationDynamicData[PacModel]:
    pipe: list[DataOperation[PacModel]] = [LimitDataTime(time_limits=time_window)]

    if config.across_twin_op == "avg":
        pipe.append(AverageOverAxis(axis=-1))
    elif config.across_twin_op == "max":
        pipe.append(MaximumOverAxis(axis=-1))
    else:
        raise ValueError("Unknown operation across twin.")

    return pac.apply_operations_pipeline(pipe)


def _get_half_time_series(
    pac: PopulationDynamicData[PacModel], trlab: TrialLabels
) -> list[np.ndarray]:
    data = []
    for half_idx in range(len(trlab.half_labels)):
        filterlab = trlab.get_filters(half=half_idx)
        filtered = pac.apply_operation(FilterDataByTrials(filterlab.filter, axis=0))
        data.append(filtered.data.mean(axis=0))
    return data


def _get_appetite_time_series_and_bars(
    pac: PopulationDynamicData[PacModel],
    trlab: TrialLabels,
    config: Figure3Config,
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
                averaged, config.twin_comp[half_idx], config
            )
        )
    return time_series, bars


def _find_pac_peaks(
    pac: PopulationDynamicData[PacModel], config: Figure3Config
) -> np.ndarray:
    pac_data = np.nanmean(pac.data, axis=0)
    time_vec = pac.time

    widths = range(*config.peak_window_range)
    peaks = np.zeros(pac_data.shape[0])
    for tr, pac_tr in enumerate(pac_data):
        peak_indices = np.array([], dtype=int)
        for width in reversed(widths):
            peak_indices, _ = find_peaks(
                pac_tr,
                width=width,
                prominence=config.peak_prominence,
            )
            if peak_indices.size:
                break
        best_peak = peak_indices[np.argmax(pac_tr[peak_indices])]
        peaks[tr] = time_vec[best_peak] * 1e3
    return peaks


def _find_pac_peaks_allrats(
    pac: PopulationDynamicData[PacModel], config: Figure3Config
) -> np.ndarray:
    pac_data = pac.data
    time_vec = pac.time

    if pac_data.ndim != 2:
        raise ValueError("PAC data must be 1D in each subject.")

    widths = range(*config.peak_window_range)
    peaks = np.zeros(pac_data.shape[0])
    for ri, pac_sub in enumerate(pac_data):
        peak_indices = np.array([], dtype=int)
        for width in reversed(widths):
            peak_indices, _ = find_peaks(
                pac_sub,
                width=width,
                prominence=config.peak_prominence,
            )
            if peak_indices.size:
                break
        best_peak = peak_indices[np.argmax(pac_sub[peak_indices])]
        peaks[ri] = time_vec[best_peak] * 1e3
    return peaks


def plot_pac_como(fig: Figure, gs: GridSpec, config: Figure3Config) -> None:
    inner_gs = gs[config.pac_como_axes[0], config.pac_como_axes[1]].subgridspec(
        len(config.twin_como), 5
    )
    trlab = TrialLabels()

    twin_diffs = _load_all_twin_diffs(config, trlab)
    vmin, vmax = _compute_como_clim(twin_diffs)
    correction_coef = len(twin_diffs) * len(twin_diffs[0])

    spec_axes: list[Axes] = []
    bar_ax_list: list[Axes] = []
    plotter = MeshPlotter(data=[], xvec=np.array([]), yvec=np.array([]))
    for i, diffs in enumerate(twin_diffs):
        for half_idx, pac_diff in enumerate(diffs):
            ax = fig.add_subplot(inner_gs[i, 2 * half_idx : 2 * (half_idx + 1)])
            spec_axes.append(ax)
            plotter = plot_pac_como_single(
                ax=ax, pac_diff=pac_diff, config=config, clim=(vmin, vmax)
            )
            if i == len(twin_diffs) - 1:
                ax.set_xlabel("Phase frequency (Hz)")
            if half_idx == 0:
                ax.set_ylabel("Amplitude frequency (Hz)")
            ax.set_title(trlab.half_labels[half_idx])

        ax = fig.add_subplot(inner_gs[i, -1])
        bar_ax_list.append(ax)
        plot_pac_como_barplot_single(
            ax=ax,
            config=config,
            pac_diffs=diffs,
            correction_coef=correction_coef,
            labels=list(trlab.half_labels_ac),
        )

    if bar_ax_list:
        ylim = (
            min(ax.get_ylim()[0] for ax in bar_ax_list),
            max(ax.get_ylim()[1] for ax in bar_ax_list),
        )
        for ax in bar_ax_list:
            ax.set_ylim(ylim)

    ColorbarPlotter(
        mesh=plotter.get_mesh(),
        fig=fig,
        parent_axes=spec_axes,
        location="top",
        shrink=0.75,
        pad=0.02,
        label=config.pac_diff_unit,
        label_loc="center",
    ).plot()


def plot_pac_trial_time(fig: Figure, gs: GridSpec, config: Figure3Config):
    pac = _get_pac_trtime(config=config)
    trials = np.arange(pac[0].data.shape[0]) + 1
    plotter = MeshPlotter(
        data=[pac.data.mean(axis=0)],
        xvec=pac.time * 1e3,
        yvec=trials,
        xlabel=config.time_unit,
        ylabel=config.trial_unit,
        vmin=config.clim_pac_trtime[0],
        vmax=config.clim_pac_trtime[1],
        colorbar=True,
        cbar_location="top",
        cbar_shrink=0.75,
        cbar_label=config.pac_norm_unit,
    )

    ax = _subplot(fig, gs, config.pac_time_trial_axes)
    plotter.plot(ax)
    ax.axvline(0, lw=3, linestyle="--", color="w")
    ax.axvline(260, lw=3, linestyle="--", color="w")

    clb = plotter.get_colorbar()
    if isinstance(clb.formatter, ScalarFormatter):
        clb.formatter.set_powerlimits((0, 0))
        clb.formatter.set_useMathText(True)


def plot_pac_trtime_shift(fig: Figure, gs: GridSpec, config: Figure3Config):
    pac = _get_pac_trtime(config=config)
    trlab = TrialLabels()
    pac_half = _get_half_time_series(pac, trlab)

    ylabel = config.pac_norm_unit if config.baseline_norm else config.pac_unit
    plotter = ComparisonIntimePlotter(
        data=pac_half,
        time=pac.time * 1e3,
        xlabel=config.time_unit,
        ylabel=ylabel,
        colors=config.colors[0],
        labels=list(trlab.half_labels),
        legend=True,
    )
    ax = _subplot(fig, gs, config.pac_overall_intime_axes)
    plotter.plot(ax)
    ax.autoscale(tight=True, axis="both")


def plot_td_trtime(fig: Figure, gs: GridSpec, config: Figure3Config):
    td_results = get_td_results()
    delta = td_results.result_data

    if config.ma_ord > 1:
        delta = moving_average(
            delta, order=config.ma_ord, kernel=config.ma_kernel, axis=1
        )
    delta_avg = delta.mean(axis=0)

    trials: np.ndarray = np.arange(1, delta_avg.shape[0] + 1)

    ax = _subplot(fig, gs, config.td_time_trial_axes)
    plotter = MeshPlotter(
        data=[delta_avg],
        xvec=td_results.time,
        yvec=trials,
        xlabel=config.time_unit,
        ylabel=config.trial_unit,
        colorbar=True,
        cbar_location="top",
        cbar_shrink=0.75,
        cbar_label=config.delta_unit,
    )
    plotter.plot(ax=ax)
    ax.axvline(0, lw=3, linestyle="--", color="w")


def plot_td_trtime_shift(fig: Figure, gs: GridSpec, config: Figure3Config):
    td_results = get_td_results()
    delta = td_results.result_data

    if config.ma_ord > 1:
        delta = moving_average(
            delta, order=config.ma_ord, kernel=config.ma_kernel, axis=1
        )
    delta_avg = delta.mean(axis=0)
    ntr = delta_avg.shape[0]

    data_fh, data_sh = delta_avg[: ntr // 2], delta_avg[ntr // 2 :]
    ax = _subplot(fig, gs, config.td_intime_axes)
    plotter = ComparisonIntimePlotter(
        data=[data_fh, data_sh],
        time=td_results.time * 1e3,
        xlabel=config.time_unit,
        ylabel=config.delta_unit,
        colors=config.colors[0],
    )
    plotter.plot(ax)


def plot_pac_corr(fig: Figure, gs: GridSpec, config: Figure3Config):
    pac = _get_pac_trtime(
        config=config, include_moving_average=True, include_time_lim=False
    )
    pac = pac.apply_operation(LimitDataTime(time_limits=config.peak_tlim, axis=-1))
    peaks = _find_pac_peaks(pac, config)
    trials = np.arange(peaks.shape[0]) + 1

    corr_analyzer = CorrelationAnalysis()
    result = corr_analyzer.run([trials, peaks])
    logger.info(
        "Monotonic correlation analysis: corr_coef: %s, pvalue: %s",
        result.result_data[0],
        result.pvalues,
    )

    scatter_kwargs = {
        "marker": config.scatter_marker,
        "color": config.scatter_color,
        "lw": config.scatter_width,
        "alpha": config.scatter_alpha,
    }

    regline_kwargs = {
        "color": config.regline_color,
        "lw": config.regline_lw,
    }

    ax = _subplot(fig, gs, axes=config.pac_corr_axes)
    plotter = CorrelationPlotter(
        data=[trials, peaks],
        scatter_kwargs=scatter_kwargs,
        regline_kwargs=regline_kwargs,
        xlabel=config.trial_unit,
        ylabel=config.pac_peaktime_label,
    )
    plotter.plot(ax)


def plot_pac_half_shift(fig: Figure, gs: GridSpec, config: Figure3Config):
    pac = _get_pac_trtime(
        config=config,
        include_moving_average=False,
        include_time_lim=False,
        include_baseline_norm=True,
    )
    pac = pac.apply_operation(LimitDataTime(time_limits=config.peak_tlim, axis=-1))

    if config.baseline_norm:
        pac = pac.apply_operation(BaselineNormalize(axis=-1))

    # pac = pac.apply_operation(
    #     LimitDataTime(time_limits=(0, np.max(config.peak_tlim)), axis=-1)
    # )

    trlab = TrialLabels()
    peaks = []
    for half_idx in range(len(trlab.half_labels)):
        filterlab = trlab.get_filters(half=half_idx)
        pac_half = pac.apply_operations_pipeline(
            [FilterDataByTrials(filterlab.filter), AverageOverAxis(axis=0)]
        )
        subject_pac_peaks = _find_pac_peaks_allrats(pac_half, config)
        peaks.append(subject_pac_peaks)

    ax = _subplot(fig, gs, axes=config.pac_shift_axes)
    plotter = SingleBoxPlotter(
        data=peaks,
        xtlabels=list(trlab.half_labels),
        ylabel=config.pac_peaktime_label,
        median_color=config.colors[0][1],
    )
    plotter.plot(ax)

    pvalue = calc_paired_pvalue(data=peaks)
    if isinstance(pvalue, np.ndarray):
        pvalue = float(pvalue[0])

    logger.info(
        f"Paired comparison of PAC peak time between First half and Second half: p={pvalue}"
    )
    plotter.add_pvalues(pairwise_pvals=[(0, 1, pvalue)])


def plot_pac_intime(fig: Figure, gs: GridSpec, config: Figure3Config):
    axes = (config.pac_intime_axes[0], config.pac_intime_axes[1])
    inner_gs = gs[axes].subgridspec(2, len(config.chans_intime) * 4)

    trlab = TrialLabels()
    intime_ax_list: list[Axes] = []
    bar_ax_list: list[Axes] = []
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
            intime_ax_list.append(ax)
            ComparisonIntimePlotter(
                data=pac_odors,
                time=pac.time * 1e3,
                xlabel=xlabel,
                ylabel=ylabel,
                time_window=_twin_to_miliseconds(config.twin_comp[half_idx]),
                colors=config.colors[half_idx],
                labels=list(trlab.appetite_labels),
                legend=half_idx == 0,
                title=title,
            ).plot(ax)

            pac_bars_data = [p.data for p in pac_odors_bar]
            pvalue = _analysis_pac_intime_bars(pac_odors_bar)
            logger.info(
                f"Paired comparison: S+ vs S- "
                f"for PAC in-time {title} - p-value: {pvalue}"
            )

            plotter = SingleBarPlotter(
                data=pac_bars_data,
                colors=config.colors[half_idx],
                xtlabels=list(trlab.half_labels_ac),
            )
            bar_ax = fig.add_subplot(inner_gs[half_idx, 4 * col + 3])
            bar_ax_list.append(bar_ax)
            plotter.plot(bar_ax)
            plotter.add_pvalues(pairwise_pvals=[(0, 1, pvalue)], line_y_offset=0.001)

    if intime_ax_list:
        ylim = (
            min(ax.get_ylim()[0] for ax in intime_ax_list),
            max(ax.get_ylim()[1] for ax in intime_ax_list),
        )
        for ax in intime_ax_list:
            ax.set_ylim(ylim)
    if bar_ax_list:
        ylim = (
            min(ax.get_ylim()[0] for ax in bar_ax_list),
            max(ax.get_ylim()[1] for ax in bar_ax_list),
        )
        for ax in bar_ax_list:
            ax.set_ylim(ylim)


def generate_figure_3(
    config: Figure3Config | None = None,
    open_in_system: bool = False,
    save: bool = True,
) -> Figure:
    if config is None:
        config = Figure3Config()
    fig, gs = make_figure(
        grid_dimensions=config.grid_dimensions, fig_grid_coeff=config.fig_grid_coeff
    )
    plot_pac_como(fig, gs, config)
    plot_pac_trial_time(fig, gs, config)
    plot_pac_trtime_shift(fig, gs, config)
    plot_pac_intime(fig, gs, config)
    plot_td_trtime(fig, gs, config)
    plot_td_trtime_shift(fig, gs, config)
    plot_pac_corr(fig, gs, config)
    plot_pac_half_shift(fig, gs, config)
    if save:
        save_figure(
            fig,
            figure_name=config.figure_name,
            dpi=config.dpi,
            open_in_system=open_in_system,
        )
    return fig


if __name__ == "__main__":
    generate_figure_3(open_in_system=True)
