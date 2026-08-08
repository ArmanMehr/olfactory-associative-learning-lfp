from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from configs import get_configs
from features.psd import WelchConfig, compute_psd
from figures.figures_base import TrialsFilter
from operations import (
    ApplyMovingAverage,
    BaselineNormalize,
    FilterDataByTrials,
    LimitDataTime,
    TakeInAxis,
)
from preprocess import PreprocessedData
from repository import DataRepository


@dataclass(frozen=True)
class TrialSelection:
    subject_index: int
    event_tag: int
    trial_index: int


@dataclass(frozen=True)
class StimulusBar:
    label: str
    time_range: tuple[float, float]
    color: str
    text_x: float | None = None


DEFAULT_TRIAL = TrialSelection(subject_index=5, event_tag=20, trial_index=6)

DEFAULT_STIMULI = (
    StimulusBar("Odor", (260, 6000), "#7ca655"),
    StimulusBar("Sound", (0, 260), "#e06742"),
)


def _hide_spines_and_ticks(ax: Axes) -> None:
    ax.spines[["right", "top", "left", "bottom"]].set_visible(False)
    ax.tick_params(
        left=False, bottom=False, labelbottom=False, labelleft=False, labeltop=False
    )


def _limit_window(
    data: PreprocessedData, time_limits: tuple[float, float]
) -> PreprocessedData:
    return LimitDataTime(time_limits=time_limits, axis=-1).apply(data)


def _prepare_lfp_data(
    repo: DataRepository,
    time_limits: tuple[float, float],
    trial: TrialSelection,
    ma_ord: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    prp_data = repo.get_all_data().apply_operations_pipeline(
        [
            LimitDataTime(time_limits=time_limits, axis=-1),
            BaselineNormalize(axis=-1),
            FilterDataByTrials(filters=TrialsFilter(etags=trial.event_tag)),
            ApplyMovingAverage(order=ma_ord, kernel="filtfilt", axis=-1),
        ]
    )
    time_ms = prp_data.time * 1e3
    traces = prp_data.pop_data[trial.subject_index].data[trial.trial_index]
    channels = list(prp_data.pop_data[0].metadata.channels)
    return time_ms, traces, channels


def _add_stimulus_bars(
    ax: Axes,
    stimuli: Sequence[StimulusBar],
    bar_offset: float = 0.2,
    text_offset: float = 0.6,
    text_x_offset: float = -300,
    bar_linewidth: float = 7,
    fontsize: int = 12,
) -> None:
    _, y_top = ax.get_ylim()
    bar_y = y_top + bar_offset

    for stim in stimuli:
        t_start, t_end = stim.time_range
        ax.plot(
            [t_start, t_end], np.ones(2) * bar_y, lw=bar_linewidth, color=stim.color
        )

        text_x = (
            stim.text_x
            if stim.text_x is not None
            else ((t_start + t_end) / 2 - text_x_offset)
        )
        ax.text(
            text_x,
            bar_y + text_offset,
            stim.label,
            fontweight="bold",
            fontsize=fontsize,
            color=stim.color,
        )


def plot_lfp_traces(
    repo: DataRepository,
    time_limits: tuple[float, float],
    ma_ord: int = 0,
    trial: TrialSelection = DEFAULT_TRIAL,
    stimuli: Sequence[StimulusBar] = DEFAULT_STIMULI,
    figsize: tuple[float, float] = (8, 5),
    trace_color: str = "k",
    trace_linewidth: float = 1,
    text_x_offset: float = -300,
) -> tuple[Figure, np.ndarray]:
    time_ms, traces, channels = _prepare_lfp_data(repo, time_limits, trial, ma_ord)

    fig, axes = plt.subplots(
        len(channels), figsize=figsize, layout="constrained", sharey=True
    )
    axes = np.atleast_1d(axes)

    for ax, trace, channel_name in zip(axes, traces, channels):
        _hide_spines_and_ticks(ax)
        ax.plot(time_ms, trace, color=trace_color, lw=trace_linewidth)
        ax.set_ylabel(channel_name, fontsize=12, fontweight="bold")

    _add_stimulus_bars(axes[0], stimuli, text_x_offset=text_x_offset)

    return fig, axes


def _load_psd_source(
    repo: DataRepository,
    time_limits: tuple[float, float] | None,
    trial: TrialSelection,
) -> tuple[PreprocessedData, tuple[float, float]]:
    prp_data = repo.get_all_data().apply_operations_pipeline(
        [
            LimitDataTime(time_limits=time_limits, axis=-1),
            FilterDataByTrials(filters=TrialsFilter(etags=trial.event_tag)),
            TakeInAxis(indices=[trial.trial_index], axis=0),
        ]
    )
    rat_data: PreprocessedData = prp_data.pop_data[trial.subject_index]

    if time_limits is None:
        time_limits = (rat_data.time[0], rat_data.time[-1])

    return rat_data, time_limits


def _validate_psd_config(
    time_limits: tuple[float, float], psd_config: WelchConfig
) -> None:
    if time_limits[0] >= 0:
        raise ValueError("Time limits should include baseline")

    if psd_config.window_duration > -time_limits[0]:
        raise ValueError(
            "The window duration in psd config must be equal or higher than baseline duration."
        )

    if psd_config.window_duration > time_limits[1]:
        raise ValueError(
            "The window duration in psd config must be equal or higher than post-stimulus duration."
        )


def _style_psd_axes(
    ax: Axes,
    is_last: bool,
    hide_freq_axis: bool,
    freqs: np.ndarray,
    tick_step: int | None,
) -> None:
    if hide_freq_axis:
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(
            left=False,
            bottom=is_last,
            labelbottom=is_last,
            labelleft=False,
            labeltop=False,
        )
        if not is_last:
            ax.spines["bottom"].set_visible(False)
    else:
        ax.spines[["right", "top"]].set_visible(False)

    if tick_step is not None:
        ax.set_xticks(np.arange(1, max(freqs) + 1, tick_step))

    if is_last:
        ax.set_xlabel("Frequency (Hz)")


def plot_spectrum_trace(
    repo: DataRepository,
    time_limits: tuple[float, float] | None,
    psd_config: WelchConfig,
    trial: TrialSelection = DEFAULT_TRIAL,
    colors: Sequence[str] | None = None,
    hide_freq_axis: bool = True,
    figsize: tuple[float, float] = (5, 5),
    series_labels: tuple[str, str] = ("Appetitive odor", "Baseline (Rest)"),
    freq_tick_step: int | None = 2,
) -> tuple[Figure, np.ndarray]:
    rat_data, time_limits = _load_psd_source(repo, time_limits, trial)
    _validate_psd_config(time_limits, psd_config)

    baseline_tlim = (time_limits[0], 0)
    stimulus_tlim = (0, time_limits[1])

    psd_baseline = compute_psd(
        _limit_window(rat_data, baseline_tlim), config=psd_config
    )
    psd_stimulus = compute_psd(
        _limit_window(rat_data, stimulus_tlim), config=psd_config
    )

    nchans = psd_stimulus.metadata.nch
    fig, axes = plt.subplots(
        nchans,
        1,
        figsize=figsize,
        constrained_layout=True,
        sharex=hide_freq_axis,
        sharey=True,
    )
    axes = np.atleast_1d(axes)

    stimulus_color = colors[0] if colors else None
    baseline_color = colors[1] if colors else None
    channel_names = list(rat_data.metadata.channels)

    for ch, ax in enumerate(axes):
        _style_psd_axes(
            ax,
            is_last=(ch == nchans - 1),
            hide_freq_axis=hide_freq_axis,
            freqs=psd_stimulus.freqs,
            tick_step=freq_tick_step,
        )

        ax.plot(
            psd_stimulus.freqs,
            psd_stimulus.data[ch],
            lw=3,
            color=stimulus_color,
            label=series_labels[0],
        )
        ax.plot(
            psd_stimulus.freqs,
            psd_baseline.data[ch],
            lw=3,
            color=baseline_color,
            label=series_labels[1],
        )

        if hide_freq_axis:
            ax.set_ylabel(channel_names[ch], fontsize=12, fontweight="bold")
        else:
            ax.set_ylabel(r"$\mathrm{PSD_{norm}}$")

        if ch == 0:
            ax.legend(frameon=False, fontsize=9, loc="upper right")

    if hide_freq_axis:
        fig.suptitle("Relative PSD by channel")

    return fig, axes


if __name__ == "__main__":
    ma_ord = 0
    time_limits = (-0.5, 6.5)

    repo = DataRepository(get_configs().PRP_DATA_BASE_PATH)
    fig, ax = plot_lfp_traces(repo, time_limits=time_limits, ma_ord=ma_ord)
    fig.savefig("figures/figure_1_lfp_traces.png", dpi=400)
    fig.savefig("figures/figure_1_lfp_traces.svg", dpi=400)

    psd_config = WelchConfig(
        window_duration=1, freq_limits=(0, 50), nfft=8192, relative_psd=True
    )
    fig, ax = plot_spectrum_trace(
        repo,
        time_limits=(-3, 3),
        psd_config=psd_config,
        colors=["#7ca655", "#e06742"],
        hide_freq_axis=True,
        freq_tick_step=None,
    )

    fig.savefig("figures/figure_1_psd_traces.png", dpi=400)
    fig.savefig("figures/figure_1_psd_traces.svg", dpi=400)

    plt.show()
