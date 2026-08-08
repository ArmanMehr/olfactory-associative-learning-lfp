from logging import getLogger
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from pydantic import BaseModel

from analysis import SimpleAnalysis
from base import PopulationData
from configs import get_configs
from features.tfd import SpectrogramData
from figures.figures_base import (
    TrialLabels,
    filter_average_spectrogram_over_trials,
    get_tf_spectrogram,
    make_figure,
    preprocess_spectrogeam,
)
from operations import (
    ApplyMovingAverage,
    AverageOverAxis,
    LimitDataTime,
    MaximumOverAxis,
    remove_bad_epochs_in_population,
)
from plotters import (
    ColorbarPlotter,
    ComparisonIntimePlotter,
    MeshPlotter,
    SingleBarPlotter,
)
from utils.plot_utils import plot_shady, save_figure
from utils.slice_utils import calc_mean_sem

logger = getLogger(__name__)


class Figure2Config(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    base_path: str = get_configs().SPC_DATA_BASE_PATH
    route: str = "."
    main_channel: int = 1
    trend_only_channel: int = 2

    baseline_norm_spec: bool = True
    baseline_norm_intime: bool = True
    baseline_norm_trtime: bool = False

    remove_badepochs: bool = True
    flim_tf: tuple[float, float] = (2.5, 12.5)
    tlim_intime: tuple[float, float] = (-0.06, 6)
    tlim_tf: tuple[float, float] = (-0.06, 6)
    twin_comp: tuple[float, float] = (0.5, 4.5)
    freq_comp: tuple[float, float] = (6, 11)
    twin_trend_op: tuple[float, float] = (0, 3)

    clim_spectrogram: tuple[float | None, float | None] = (0, 0.04)
    clim_time_trial: tuple[float | None, float | None] = (None, None)

    across_twin_op: Literal["avg", "max"] = "avg"
    ma_ord: int = 16
    ma_kernel: Literal["filt", "filtfilt"] = "filt"
    colors: tuple[list[str], list[str]] = (
        get_configs().INTIME_COMP_COLORS_1,
        get_configs().INTIME_COMP_COLORS_2,
    )

    pow_bandname: str = "Theta"
    pow_unit_norm: str = r"Normalized power $\mathrm{(V^2)}$"
    pow_unit: str = r"Power $\mathrm{(V^2)}$"
    freq_unit: str = "Frequency (Hz)"
    time_unit: str = "Time (ms)"
    trial_unit: str = "Trial number"

    spow_tf_axes: tuple[slice, slice] = (slice(0, 2), slice(0, 4))
    spow_tf_cbar: tuple[slice, slice] = (slice(0, 2), slice(4, 5))
    spow_intime_axes: tuple[slice, slice] = (slice(2, 3), slice(0, 4))
    spow_bar_axes: tuple[slice, slice] = (slice(3, 4), slice(0, 4))
    spow_timetrial_axes1: tuple[slice, slice] = (slice(0, 3), slice(4, 6))
    spow_timetrial_axes2: tuple[slice, slice] = (slice(0, 3), slice(6, 8))
    spow_trialstrend_axes1: tuple[slice, slice] = (slice(3, 4), slice(4, 6))
    spow_trialstrend_axes2: tuple[slice, slice] = (slice(3, 4), slice(6, 8))

    grid_dimensions: tuple[int, int] = (4, 8)
    fig_grid_coeff: tuple[float, float] = (2.25, 2)
    figure_name: str = "figure_2"
    dpi: int = 300


def plot_spow_tf(fig: Figure, gs: GridSpec, config: Figure2Config) -> None:
    spow = get_tf_spectrogram(base_path=config.base_path, route=config.route)
    spow = preprocess_spectrogeam(
        spow,
        channel=config.main_channel,
        tlim=config.tlim_tf,
        flim=config.flim_tf,
        baseline_norm=config.baseline_norm_spec,
        average_over_freqs=False,
    )

    if config.remove_badepochs:
        remove_bad_epochs_in_population(spow, axis=0)

    axes = config.spow_tf_axes
    gs_inner = gs[axes[0], axes[1]].subgridspec(2, 2)

    twin_comp = [tc * 1e3 for tc in config.twin_comp]

    rect_x = twin_comp[0]
    rect_y = config.freq_comp[0]
    width = abs(twin_comp[1] - rect_x)
    height = abs(config.freq_comp[1] - rect_y)
    rectangle = ((rect_x, rect_y), width, height)

    trial_labels = TrialLabels()
    mesh: QuadMesh | None = None
    spec_axes: list[Axes] = []
    for row in range(2):
        for col in range(2):
            ax = fig.add_subplot(gs_inner[row, col])
            spec_axes.append(ax)

            trlab = trial_labels.get_filters(half=col, appetite=row)
            spow_tmp = filter_average_spectrogram_over_trials(
                spow, trials_filter=trlab.filter
            )

            time = spow_tmp.time * 1e3
            freqs = spow_tmp[0].freqs

            xlabel = config.time_unit if row == 1 else ""
            ylabel = config.freq_unit if col == 0 else ""

            plotter = MeshPlotter(
                data=[spow_tmp.data.mean(axis=0)],
                xvec=time,
                yvec=freqs,
                shading="gouraud",
                vmin=config.clim_spectrogram[0],
                vmax=config.clim_spectrogram[1],
                rectangle=rectangle,
            )
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(trlab.label)
            plotter.plot(ax)
            mesh = plotter.get_mesh()

    if mesh is None:
        raise ValueError("No spectrogram mesh was created.")

    label = config.pow_unit_norm if config.baseline_norm_spec else config.pow_unit
    ColorbarPlotter(
        mesh=mesh,
        fig=fig,
        parent_axes=spec_axes,
        location="right",
        shrink=0.75,
        pad=0.02,
        ticks_pos="right",
        label=label,
        label_loc="center",
    ).plot()


def plot_spow_intime(fig: Figure, gs: GridSpec, config: Figure2Config) -> None:
    spow = get_tf_spectrogram(base_path=config.base_path, route=config.route)
    spow = preprocess_spectrogeam(
        spow,
        channel=config.main_channel,
        tlim=config.tlim_intime,
        flim=config.freq_comp,
        baseline_norm=config.baseline_norm_intime,
        average_over_freqs=True,
    )
    if config.remove_badepochs:
        remove_bad_epochs_in_population(spow, axis=0)

    axes = config.spow_intime_axes
    gs_inner = gs[axes[0], axes[1]].subgridspec(1, 2)

    twin_comp = (config.twin_comp[0] * 1e3, config.twin_comp[1] * 1e3)
    time_vec = spow.time * 1e3

    trial_labels = TrialLabels()
    ax_list = []
    for col in range(2):
        ax = fig.add_subplot(gs_inner[:, col])
        ax_list.append(ax)

        comparison_data = []
        plot_labels = []
        for idx in range(2):
            trlab = trial_labels.get_filters(half=col, appetite=idx)
            spow_tmp = filter_average_spectrogram_over_trials(
                spow, trials_filter=trlab.filter
            )
            comparison_data.append(spow_tmp.data)
            plot_labels.append(trial_labels.appetite_labels[idx])

        xlabel = config.time_unit

        pow_label = (
            config.pow_unit_norm if config.baseline_norm_intime else config.pow_unit
        )
        ylabel = pow_label if col == 0 else ""

        title = trial_labels.half_labels[col]
        plotter = ComparisonIntimePlotter(
            data=comparison_data,
            time=time_vec,
            labels=plot_labels,
            time_window=twin_comp,
            colors=config.colors[col],
            legend=True,
            legend_fontsize=7,
        )
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title)
        plotter.plot(ax)

    ylim = (
        min(ax.get_ylim()[0] for ax in ax_list),
        max(ax.get_ylim()[1] for ax in ax_list),
    )
    for ax in ax_list:
        ax.set_ylim(ylim)


def plot_spow_bars(fig: Figure, gs: GridSpec, config: Figure2Config) -> None:
    spow = get_tf_spectrogram(base_path=config.base_path, route=config.route)
    spow = preprocess_spectrogeam(
        spow,
        channel=config.main_channel,
        tlim=config.tlim_intime,
        flim=config.freq_comp,
        baseline_norm=config.baseline_norm_intime,
        average_over_freqs=True,
    )
    spow = spow.apply_operation(LimitDataTime(time_limits=config.twin_comp, axis=-1))

    if config.remove_badepochs:
        remove_bad_epochs_in_population(spow, axis=0)

    if config.across_twin_op == "avg":
        spow = spow.apply_operation(AverageOverAxis(axis=-1))
    elif config.across_twin_op == "max":
        spow = spow.apply_operation(MaximumOverAxis(axis=-1))
    else:
        raise ValueError("Unknown operation across twin.")

    axes = config.spow_bar_axes
    gs_inner = gs[axes[0], axes[1]].subgridspec(1, 2)

    trial_labels = TrialLabels()
    ax_list = []
    for col in range(2):
        ax = fig.add_subplot(gs_inner[:, col])
        ax_list.append(ax)

        plot_labels: list[str] = []
        analysis_data: list[PopulationData[SpectrogramData]] = []
        for idx in range(2):
            trlab = trial_labels.get_filters(half=col, appetite=idx)
            spow_tmp = filter_average_spectrogram_over_trials(
                spow, trials_filter=trlab.filter
            )
            analysis_data.append(spow_tmp)
            plot_labels.append(trial_labels.appetite_labels[idx])

        analysis_result = SimpleAnalysis(
            pop_data_comp=analysis_data[1], paired=True
        ).run(analysis_data[0])

        pow_label = (
            config.pow_unit_norm if config.baseline_norm_intime else config.pow_unit
        )
        ylabel = pow_label if col == 0 else ""

        comparison_data = [cdat.data for cdat in analysis_data]
        plotter = SingleBarPlotter(
            data=comparison_data,
            xtlabels=plot_labels,
            bar_width=0.75,
            colors=config.colors[col],
            yoffset=0.005,
        )
        plotter.plot(ax)
        ax.set_ylabel(ylabel, fontsize=10)

        if isinstance(analysis_result.pvalues, np.ndarray):
            pvalue = float(analysis_result.pvalues[0])
        else:
            pvalue = analysis_result.pvalues

        logger.info(
            f"{trial_labels.appetite_labels[0]} vs {trial_labels.appetite_labels[1]} "
            f"p-value in {trial_labels.half_labels[col]}: {pvalue}"
        )
        plotter.add_pvalues(pairwise_pvals=[(0, 1, pvalue)])

    ylim = (
        min(ax.get_ylim()[0] for ax in ax_list),
        max(ax.get_ylim()[1] for ax in ax_list),
    )
    for ax in ax_list:
        ax.set_ylim(ylim)


def plot_spow_time_trial_single_chan(
    chan: int,
    fig: Figure,
    gs: GridSpec,
    axes: tuple[slice, slice],
    config: Figure2Config,
) -> None:
    spow = get_tf_spectrogram(base_path=config.base_path, route=config.route)
    spow = preprocess_spectrogeam(
        spow,
        channel=chan,
        tlim=config.tlim_intime,
        flim=config.freq_comp,
        baseline_norm=config.baseline_norm_trtime,
        average_over_freqs=True,
    )

    if config.ma_ord > 1:
        spow = spow.apply_operation(
            ApplyMovingAverage(
                order=config.ma_ord, kernel=config.ma_kernel, valid_range=True, axis=0
            ),
        )
    spow_data = spow.data.mean(axis=0)

    ax = fig.add_subplot(gs[axes[0], axes[1]])

    twin = [tc * 1e3 for tc in config.twin_trend_op]
    time = spow.time * 1e3
    additive_trnum = config.ma_ord if config.ma_kernel == "filt" else config.ma_ord // 2
    trials = np.arange(0, spow_data.shape[0]) + additive_trnum

    xlabel = config.time_unit
    ylabel = config.trial_unit

    cbar_label = (
        config.pow_unit_norm if config.baseline_norm_trtime else config.pow_unit
    )

    mathrm_idx = cbar_label.find("mathrm")
    if mathrm_idx > 0:
        mathrm_idx -= 3

    title = (
        f"{config.pow_bandname} {cbar_label[:mathrm_idx].lower()}"
        f" in {spow.pop_data[0].metadata.channels[chan]}"
    )
    plotter = MeshPlotter(
        data=[spow_data],
        xvec=time,
        yvec=trials,
        vmin=config.clim_time_trial[0],
        vmax=config.clim_time_trial[1],
        colorbar=True,
        cbar_location="top",
        cbar_shrink=0.75,
        cbar_label=cbar_label,
        title=title,
    )
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    plotter.plot(ax)

    for tw in twin:
        ax.axvline(tw, linestyle="--", lw=4, color="w")


def plot_spow_time_trial(
    fig: Figure,
    gs: GridSpec,
    config: Figure2Config,
):
    channels = (config.main_channel, config.trend_only_channel)
    axes_list = (config.spow_timetrial_axes1, config.spow_timetrial_axes2)
    for chan, axes in zip(channels, axes_list):
        plot_spow_time_trial_single_chan(
            chan=chan, fig=fig, gs=gs, axes=axes, config=config
        )


def plot_spow_trend_single_chan(
    chan: int,
    fig: Figure,
    gs: GridSpec,
    axes: tuple[slice, slice],
    config: Figure2Config,
) -> None:
    spow = get_tf_spectrogram(base_path=config.base_path, route=config.route)
    spow = preprocess_spectrogeam(
        spow,
        channel=chan,
        tlim=config.tlim_intime,
        flim=config.freq_comp,
        baseline_norm=config.baseline_norm_trtime,
        average_over_freqs=True,
    )
    spow = spow.apply_operations_pipeline(
        [
            LimitDataTime(time_limits=config.twin_trend_op, axis=-1),
            ApplyMovingAverage(
                order=config.ma_ord, kernel=config.ma_kernel, valid_range=True, axis=0
            ),
        ]
    )

    if config.across_twin_op == "avg":
        spow = spow.apply_operation(AverageOverAxis(axis=-1))
    elif config.across_twin_op == "max":
        spow = spow.apply_operation(MaximumOverAxis(axis=-1))
    else:
        raise ValueError("Unknown operation across twin.")
    spow_data = spow.data

    ax = fig.add_subplot(gs[axes[0], axes[1]])

    ylabel = config.pow_unit
    xlabel = config.trial_unit

    additive_trnum = config.ma_ord if config.ma_kernel == "filt" else config.ma_ord // 2
    trials = np.arange(0, spow_data.shape[1]) + additive_trnum
    mean, sem = calc_mean_sem(spow_data, axis=0)
    plot_shady(trials, mean, sem, color=config.colors[0][0], ax=ax)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)


def plot_spow_trend(
    fig: Figure,
    gs: GridSpec,
    config: Figure2Config,
):
    channels = (config.main_channel, config.trend_only_channel)
    axes_list = (config.spow_trialstrend_axes1, config.spow_trialstrend_axes2)
    for chan, axes in zip(channels, axes_list):
        plot_spow_trend_single_chan(chan=chan, fig=fig, gs=gs, axes=axes, config=config)


def generate_figure_2(
    config: Figure2Config | None = None,
    open_in_system: bool = False,
    save: bool = True,
) -> Figure:
    if config is None:
        config = Figure2Config()
    fig, gs = make_figure(
        grid_dimensions=config.grid_dimensions, fig_grid_coeff=config.fig_grid_coeff
    )
    plot_spow_tf(fig, gs, config=config)
    plot_spow_intime(fig, gs, config=config)
    plot_spow_bars(fig, gs, config=config)
    plot_spow_time_trial(fig, gs, config=config)
    plot_spow_trend(fig, gs, config=config)
    if save:
        save_figure(
            fig,
            figure_name=config.figure_name,
            dpi=config.dpi,
            open_in_system=open_in_system,
        )
    return fig


if __name__ == "__main__":
    generate_figure_2(open_in_system=True)
