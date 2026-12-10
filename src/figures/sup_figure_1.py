from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pydantic import BaseModel
from scipy.io import loadmat, wavfile

from features.psd import WelchConfig, calculate_welch_psd
from utils.plot_utils import plot_shady, save_figure
from utils.slice_utils import calc_mean_sem, limit_array


class SupFigure1Config(BaseModel):
    audio_path: Path = Path("data/auditory/sound.wav")
    stimulus_train_path: Path = Path("data/auditory/stimulus_train_audTest.mat")
    stimulus_key: str = "stimulus_train"
    stimulus_time_offset: float = 19.275
    inter_stimulus_interval: float = 36.033
    time_range: tuple[float, float] = (-0.26, 0.26)
    noise_time_range: tuple[float, float] = (-0.2, 0.0)
    cue_time_range: tuple[float, float] = (0.0, 0.2)
    n_jobs: int = -1

    welch_nperseg: int | None = None
    colors: tuple[str, str, str] = ("darkblue", "royalblue", "gray")
    labels: tuple[str, str, str] = (
        "S+ auditory cue",
        "S- auditory cue",
        "Background noise",
    )
    line_width: float = 2.5
    fill_alpha: float = 0.3
    legend_fontsize: int = 10
    hide_top_right_spines: bool = True
    figure_size: tuple[float, float] = (7.0, 4.0)
    x_label: str = "Frequency (kHz)"
    y_label: str = "Power (dB)"
    x_tick_start: int = 0
    x_tick_stop: int = 25
    x_tick_step: int = 2
    figure_name: str = "sup_figure_1"
    figure_base_path: Path = Path("figures")
    dpi: int = 300


def _process_trial(
    index: int,
    stimulus_train: np.ndarray,
    audio: np.ndarray,
    sample_rate: int,
    config: SupFigure1Config,
) -> tuple[bool, np.ndarray]:
    start = config.stimulus_time_offset + index * config.inter_stimulus_interval
    trial_length = int((config.time_range[1] - config.time_range[0]) * sample_rate) - 1
    start_sample = round((start + config.time_range[0]) * sample_rate)
    trial = audio[start_sample : start_sample + trial_length]
    if len(trial) != trial_length:
        raise ValueError(f"Audio recording does not contain complete trial {index}")
    return bool(stimulus_train[index]), trial


def _epoch_audio(config: SupFigure1Config) -> tuple[list[np.ndarray], np.ndarray, int]:
    sample_rate, audio = wavfile.read(config.audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(audio.dtype)
    try:
        stimulus_train = np.asarray(
            loadmat(
                config.stimulus_train_path,
                struct_as_record=True,
                squeeze_me=True,
                mat_dtype=True,
            )[config.stimulus_key]
        ).reshape(-1)
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(
            f"Could not load stimulus train from {config.stimulus_train_path}"
        ) from error

    from joblib import Parallel, delayed

    epochs = Parallel(n_jobs=config.n_jobs, backend="loky")(
        delayed(_process_trial)(i, stimulus_train, audio, sample_rate, config)
        for i in range(len(stimulus_train))
    )
    by_condition = [[], []]
    for is_stimulus, trial in epochs:
        by_condition[0 if is_stimulus else 1].append(trial)

    n_samples = int((config.time_range[1] - config.time_range[0]) * sample_rate) - 1
    time = np.linspace(*config.time_range, n_samples)
    return [np.asarray(group) for group in by_condition], time, sample_rate


def _calculate_spectrum(
    data: np.ndarray, sample_rate: int, config: SupFigure1Config
) -> tuple[np.ndarray, np.ndarray]:
    nperseg = config.welch_nperseg or min(256, data.shape[1])
    welch_config = WelchConfig(
        window_duration=nperseg / sample_rate,
        overlap_ratio=0.5,
        nfft=None,
    )
    return calculate_welch_psd(data, sample_rate, welch_config, axis=1)


def _plot_spectrum(
    ax: Axes,
    frequencies: np.ndarray,
    spectra: Sequence[np.ndarray],
    config: SupFigure1Config,
) -> None:
    for psd, color, label in zip(spectra, config.colors, config.labels):
        mean, sem = calc_mean_sem(10 * np.log10(psd), axis=0)
        plot_shady(
            frequencies * 1e-3,
            mean,
            sem,
            color=color,
            label=label,
            line_width=config.line_width,
            fill_alpha=config.fill_alpha,
            ax=ax,
        )

    ax.legend(frameon=False, fontsize=config.legend_fontsize)
    ax.set_xlabel(config.x_label)
    ax.set_ylabel(config.y_label)
    ax.set_xticks(
        np.arange(config.x_tick_start, config.x_tick_stop, config.x_tick_step)
    )
    ax.autoscale(tight=True, axis="x")
    if config.hide_top_right_spines:
        ax.spines[["top", "right"]].set_visible(False)


def plot_sup_fig_1(config: SupFigure1Config) -> Figure:
    epochs, time, sample_rate = _epoch_audio(config)
    noise, _ = limit_array(epochs[0], time, config.noise_time_range, axis=1)
    cue_s_plus, _ = limit_array(epochs[0], time, config.cue_time_range, axis=1)
    cue_s_minus, _ = limit_array(epochs[1], time, config.cue_time_range, axis=1)
    frequencies, psd_noise = _calculate_spectrum(noise, sample_rate, config)
    _, psd_s_plus = _calculate_spectrum(cue_s_plus, sample_rate, config)
    _, psd_s_minus = _calculate_spectrum(cue_s_minus, sample_rate, config)

    fig, ax = plt.subplots(figsize=config.figure_size, layout="constrained")
    _plot_spectrum(ax, frequencies, (psd_s_plus, psd_s_minus, psd_noise), config)
    return fig


def generate_sup_fig_1(
    config: SupFigure1Config | None = None,
    open_in_system: bool = False,
    save: bool = True,
) -> Figure:
    config = config or SupFigure1Config()
    fig = plot_sup_fig_1(config)
    if save:
        save_figure(
            fig,
            figure_name=config.figure_name,
            base_path=config.figure_base_path,
            dpi=config.dpi,
            open_in_system=open_in_system,
        )
    return fig


if __name__ == "__main__":
    generate_sup_fig_1(open_in_system=True)
