from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch
from pydantic import BaseModel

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
from utils.plot_utils import save_figure


class Figure1TracesConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    base_path: str = get_configs().PRP_DATA_BASE_PATH
    ma_ord: int = 0
    time_limits: tuple[float, float] = (-0.5, 6.5)
    vertical_line_times_s: list[float] = [0]
    trace_figsize: tuple[float, float] = (8, 5)

    psd_baseline_time_limits: tuple[float, float] = (-3, 0)
    psd_stimulus_time_limits: tuple[float, float] = (0.26, 3.26)
    psd_window_duration: int = 1
    psd_freq_limits: tuple[float, float] = (0, 50)
    psd_nfft: int = 8192
    psd_relative: bool = True
    psd_hide_freq_axis: bool = True
    psd_freq_tick_step: int | None = None
    psd_series_labels: tuple[str, str] = ("Appetitive odor", "Baseline (Rest)")
    psd_figsize: tuple[float, float] = (5, 5)
    colors: tuple[str, str] = ("navy", "royalblue")

    figure_name: str = "figure_1_traces"
    dpi: int = 500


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
    StimulusBar("Odor\n260–6000 ms", (260, 6000), "black"),
    StimulusBar("Sound\n0–100 ms", (0, 100), "gray"),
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
    bar_linewidth: float = 7,
    fontsize: int = 9,
) -> float:
    _, y_top = ax.get_ylim()
    bar_y = y_top + bar_offset

    for stim in stimuli:
        t_start, t_end = stim.time_range
        ax.plot(
            [t_start, t_end],
            np.ones(2) * bar_y,
            lw=bar_linewidth,
            color=stim.color,
            solid_capstyle="butt",
        )
        text_x = stim.text_x if stim.text_x is not None else (t_start + t_end) / 2
        ax.text(
            text_x,
            bar_y + text_offset,
            stim.label,
            ha="center",
            fontweight="semibold",
            fontsize=fontsize,
            color=stim.color,
        )
    return bar_y


def plot_lfp_traces(
    repo: DataRepository,
    time_limits: tuple[float, float],
    ma_ord: int = 0,
    trial: TrialSelection = DEFAULT_TRIAL,
    stimuli: Sequence[StimulusBar] = DEFAULT_STIMULI,
    figsize: tuple[float, float] = (8, 5),
    trace_color: str = "k",
    trace_linewidth: float = 1,
    vertical_line_times_s: Sequence[float] = (0.0, 6.0),
) -> tuple[Figure, np.ndarray]:
    time_ms, traces, channels = _prepare_lfp_data(repo, time_limits, trial, ma_ord)

    fig, axes = plt.subplots(
        len(channels), figsize=figsize, layout="constrained", sharey=True
    )
    axes = np.atleast_1d(axes)

    for ax, trace, channel_name in zip(axes, traces, channels):
        _hide_spines_and_ticks(ax)
        ax.plot(time_ms, trace, color=trace_color, lw=trace_linewidth)
        ax.set_xlim(np.asarray(time_limits) * 1e3)
        ax.set_ylabel(channel_name, fontsize=12, fontweight="bold")

    bar_y = _add_stimulus_bars(axes[0], stimuli)
    for time_s in vertical_line_times_s:
        time_ms = time_s * 1e3
        fig.add_artist(
            ConnectionPatch(
                xyA=(time_ms, bar_y),
                coordsA=axes[0].transData,
                xyB=(time_ms, 0),
                coordsB=axes[-1].get_xaxis_transform(),
                axesA=axes[0],
                axesB=axes[-1],
                color="gray",
                linewidth=2,
                linestyle="--",
                alpha=0.8,
                zorder=10,
                clip_on=False,
            )
        )

    return fig, axes


def _load_psd_source(
    repo: DataRepository,
    time_limits: tuple[float, float],
    trial: TrialSelection,
) -> PreprocessedData:
    prp_data = repo.get_all_data().apply_operations_pipeline(
        [
            LimitDataTime(time_limits=time_limits, axis=-1),
            FilterDataByTrials(filters=TrialsFilter(etags=trial.event_tag)),
            TakeInAxis(indices=[trial.trial_index], axis=0),
        ]
    )
    return prp_data.pop_data[trial.subject_index]


def _validate_psd_config(
    baseline_time_limits: tuple[float, float],
    stimulus_time_limits: tuple[float, float],
    psd_config: WelchConfig,
) -> None:
    if baseline_time_limits[1] > stimulus_time_limits[0]:
        raise ValueError("Baseline window must end before the stimulus window starts")

    for name, tlim in (
        ("baseline", baseline_time_limits),
        ("stimulus", stimulus_time_limits),
    ):
        if tlim[0] >= tlim[1]:
            raise ValueError(f"PSD {name} time limits must be increasing, got {tlim}")

        window_duration = tlim[1] - tlim[0]
        if psd_config.window_duration > window_duration:
            raise ValueError(
                f"The window duration in psd config must be lower or equal to the "
                f"psd {name} window duration ({window_duration})."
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
    baseline_time_limits: tuple[float, float],
    stimulus_time_limits: tuple[float, float],
    psd_config: WelchConfig,
    trial: TrialSelection = DEFAULT_TRIAL,
    colors: Sequence[str] | None = None,
    hide_freq_axis: bool = True,
    figsize: tuple[float, float] = (5, 5),
    series_labels: tuple[str, str] = ("Appetitive odor", "Baseline (Rest)"),
    freq_tick_step: int | None = 2,
) -> tuple[Figure, np.ndarray]:
    _validate_psd_config(baseline_time_limits, stimulus_time_limits, psd_config)

    rat_data = _load_psd_source(
        repo,
        (
            min(baseline_time_limits[0], stimulus_time_limits[0]),
            max(baseline_time_limits[1], stimulus_time_limits[1]),
        ),
        trial,
    )

    psd_baseline = compute_psd(
        _limit_window(rat_data, baseline_time_limits), config=psd_config
    )
    psd_stimulus = compute_psd(
        _limit_window(rat_data, stimulus_time_limits), config=psd_config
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


def generate_figure_1_traces(
    config: Figure1TracesConfig | None = None,
    save: bool = True,
) -> tuple[Figure, Figure]:
    if config is None:
        config = Figure1TracesConfig()

    repo = DataRepository(config.base_path)
    fig_lfp, _ = plot_lfp_traces(
        repo,
        time_limits=config.time_limits,
        vertical_line_times_s=config.vertical_line_times_s,
        ma_ord=config.ma_ord,
        figsize=config.trace_figsize,
    )

    psd_config = WelchConfig(
        window_duration=config.psd_window_duration,
        freq_limits=config.psd_freq_limits,
        nfft=config.psd_nfft,
        relative_psd=config.psd_relative,
    )
    fig_psd, _ = plot_spectrum_trace(
        repo,
        baseline_time_limits=config.psd_baseline_time_limits,
        stimulus_time_limits=config.psd_stimulus_time_limits,
        psd_config=psd_config,
        colors=list(config.colors),
        hide_freq_axis=config.psd_hide_freq_axis,
        freq_tick_step=config.psd_freq_tick_step,
        series_labels=config.psd_series_labels,
        figsize=config.psd_figsize,
    )

    if save:
        save_figure(
            fig_lfp,
            figure_name=config.figure_name,
            base_path=Path(get_configs().FIGURES_BASE_PATH),
            dpi=config.dpi,
            open_in_system=True,
        )
        save_figure(
            fig_psd,
            figure_name=f"{config.figure_name}_psd",
            base_path=Path(get_configs().FIGURES_BASE_PATH),
            dpi=config.dpi,
            open_in_system=True,
        )
    return fig_lfp, fig_psd


if __name__ == "__main__":
    generate_figure_1_traces()
