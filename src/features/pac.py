import shutil
from collections.abc import Generator
from datetime import timedelta
from logging import getLogger
from pathlib import Path
from time import perf_counter
from typing import ClassVar, Literal, cast

import numpy as np
from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict, Field, model_validator

import utils.slice_utils as su
from base import DynamicDataModelBase, EpochTags, SubjectMetadata
from configs import get_configs
from features.tfd import WaveletConfig, cwt
from preprocess import PreprocessedData
from utils.file_utils import save_json, save_pickle

logger = getLogger(__name__)

PAC_DATA_BASE_PATH = get_configs().PAC_DATA_BASE_PATH
RATS_SAVEDATA_PREFIX = get_configs().RATS_SAVEDATA_PREFIX


class PacConfig(BaseModel):
    """Configuration for Phase-Amplitude Coupling analysis."""

    mode: Literal["comodulogram", "intime", "full"] = "intime"
    nbins: int = 9
    twin: float | tuple[float, float] = 1.0
    tovp: float = 0.9
    fph: tuple[float, float] = (4, 8)
    famp: tuple[float, float] = (35, 45)
    fres: int = 2
    wavelet: str = "cmorl1.5-1.0"
    wavelet_method: str = "fft"
    n_jobs: int = -1

    @model_validator(mode="after")
    def _validate_twin(self) -> "PacConfig":
        if self.mode == "comodulogram" and not isinstance(self.twin, tuple):
            raise ValueError("`twin` must be a tuple in `comodulogram` mode.")
        if self.mode != "comodulogram" and not isinstance(self.twin, float):
            raise ValueError("`twin` must be a float in `intime` or `full` mode.")
        return self


class PacModel(DynamicDataModelBase):
    """Container for PAC results."""

    model_config: ClassVar[ConfigDict] = {
        "arbitrary_types_allowed": True,
        "validate_assignment": True,
    }

    data: np.ndarray = Field(
        default_factory=lambda: np.array([], dtype=get_configs().DEFAULT_PAC_DTYPE)
    )
    fph: np.ndarray = Field(default_factory=lambda: np.array([]))
    famp: np.ndarray = Field(default_factory=lambda: np.array([]))
    config: PacConfig = Field(default_factory=PacConfig)


def _extract_phase_bins(phase: np.ndarray, nbins: int) -> np.ndarray:
    """Discretise phase angles in [0, 2π) into integer bin indices."""
    bins = np.floor(phase * nbins / (2 * np.pi)).astype(int)
    return np.clip(bins, 0, nbins - 1)


def pac_mi(phase_bins: np.ndarray, amp: np.ndarray, nbins: int) -> np.ndarray:
    """
    Compute modulation index (MI) between phase bins and amplitude envelope.

    Parameters
    ----------
    phase_bins : np.ndarray, shape (n_phase_freqs, n_time)
    amp : np.ndarray, shape (n_amp_freqs, n_time)
    nbins : int

    Returns
    -------
    mi : np.ndarray, shape (n_phase_freqs, n_amp_freqs)
    """
    n_ph, n_am = phase_bins.shape[0], amp.shape[0]
    mi = np.zeros((n_ph, n_am))
    log_nbins = np.log2(nbins)

    for i in range(n_ph):
        idx = phase_bins[i]
        counts = np.bincount(idx, minlength=nbins)
        valid = counts > 0
        for j in range(n_am):
            sums = np.bincount(idx, weights=amp[j], minlength=nbins)
            means = np.zeros(nbins)
            means[valid] = sums[valid] / counts[valid]
            total = means.sum()
            if total == 0:
                continue
            P = means / total
            nz = P > 0
            entropy = -np.sum(P[nz] * np.log2(P[nz]))
            mi[i, j] = (log_nbins - entropy) / log_nbins

    return mi


def _make_wavelet_config(
    frange: tuple[float, float], config: PacConfig
) -> WaveletConfig:
    return WaveletConfig(
        frange=frange,
        fres=config.fres,
        method=config.wavelet_method,
        wavelet=config.wavelet,
    )


def _ensure_2d(
    data_phase: np.ndarray, data_amp: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes match and ensure signals are at least 2D (channels × time)."""
    if data_phase.shape != data_amp.shape:
        raise ValueError("Phase and amplitude data must have the same shape.")
    if data_phase.ndim == 1:
        return data_phase[np.newaxis], data_amp[np.newaxis]
    return data_phase, data_amp


def _extract_phase_amp(
    data_phase: np.ndarray,
    data_amp: np.ndarray,
    sf: float,
    config: PacConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute instantaneous phase and amplitude envelope via CWT.

    Returns
    -------
    phase : np.ndarray   Phase in [0, 2π).
    fph_vec : np.ndarray
    amp : np.ndarray     Amplitude envelope.
    famp_vec : np.ndarray
    """
    fph_vec, tfd_ph = cwt(
        data_phase, sf=sf, config=_make_wavelet_config(config.fph, config)
    )
    famp_vec, tfd_amp = cwt(
        data_amp, sf=sf, config=_make_wavelet_config(config.famp, config)
    )

    phase = np.angle(tfd_ph)
    phase[phase < 0] += 2 * np.pi

    return phase, fph_vec, np.abs(tfd_amp), famp_vec


def _compute_comodulogram(
    phase: np.ndarray,
    amp: np.ndarray,
    times: np.ndarray,
    config: PacConfig,
) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = cast(tuple[float, float], config.twin)
    idx = np.where((times >= lo) & (times <= hi))[0]

    phase_bins = _extract_phase_bins(phase.take(idx, axis=-1), config.nbins)
    amp_sliced = amp.take(idx, axis=-1)
    n_trials = phase_bins.shape[1]

    results = Parallel(n_jobs=config.n_jobs)(
        delayed(pac_mi)(phase_bins[:, tr], amp_sliced[:, tr], config.nbins)
        for tr in range(n_trials)
    )
    return np.array(results, dtype=get_configs().DEFAULT_PAC_DTYPE), np.array([])


def _compute_windowed(
    phase: np.ndarray,
    amp: np.ndarray,
    times: np.ndarray,
    sf: float,
    config: PacConfig,
) -> tuple[np.ndarray, np.ndarray]:
    twin_sec = cast(float, config.twin)
    phase_wins, win_times = su.sliding_windows(
        phase, sf, twin_sec, config.tovp, axis=-1
    )
    amp_wins = su.sliding_windows(amp, sf, twin_sec, config.tovp, axis=-1)[0]

    phase_bins = _extract_phase_bins(phase_wins, config.nbins)
    n_wins, n_trials = phase_bins.shape[0], phase_bins.shape[2]

    if config.mode == "full":
        calc = lambda pb, ab: pac_mi(pb, ab, config.nbins)
    else:
        calc = lambda pb, ab: float(pac_mi(pb, ab, config.nbins).mean())

    def _process_window(w: int) -> list:
        return [
            calc(phase_bins[w, :, tr], amp_wins[w, :, tr]) for tr in range(n_trials)
        ]

    win_results = Parallel(n_jobs=config.n_jobs)(
        delayed(_process_window)(w) for w in range(n_wins)
    )
    pac_data = np.moveaxis(
        np.array(win_results, dtype=get_configs().DEFAULT_PAC_DTYPE).squeeze(), 0, -1
    )
    return pac_data, win_times + times[0]


def compute_pac(
    data_phase: np.ndarray,
    data_amp: np.ndarray,
    times: np.ndarray,
    sample_rate: float,
    config: PacConfig,
) -> PacModel:
    """
    Compute Phase-Amplitude Coupling from raw signals.

    Parameters
    ----------
    data_phase, data_amp : np.ndarray
        1D or 2D (channels × time) signals of identical shape.
    times : np.ndarray
        Time vector matching the signal length.
    sample_rate : float
        Sampling frequency in Hz.
    config : PacConfig

    Returns
    -------
    PacModel
    """
    data_phase, data_amp = _ensure_2d(data_phase, data_amp)
    phase, fph_vec, amp, famp_vec = _extract_phase_amp(
        data_phase, data_amp, sample_rate, config
    )

    if config.mode == "comodulogram":
        pac_data, time_out = _compute_comodulogram(phase, amp, times, config)
    else:
        pac_data, time_out = _compute_windowed(phase, amp, times, sample_rate, config)

    return PacModel(
        data=pac_data,
        time=time_out,
        fph=fph_vec,
        famp=famp_vec,
        config=config,
        metadata=SubjectMetadata(),
        prp_config=None,
    )


def _tags_split_generator(tags: EpochTags, n_chunks: int) -> Generator[EpochTags]:
    trials_chunks = np.array_split(tags.trials, n_chunks)
    block_chunks = np.array_split(tags.blocks, n_chunks)
    etag_chunks = np.array_split(tags.etags, n_chunks)
    etime_chunks = np.array_split(tags.etimes, n_chunks)
    btagtime_chunks = np.array_split(tags.btagtimes, n_chunks)
    for trials_c, block_c, etag_c, etime_c, btagtime_c in zip(
        trials_chunks, block_chunks, etag_chunks, etime_chunks, btagtime_chunks
    ):
        yield EpochTags.model_validate(
            {
                "trials": trials_c,
                "blocks": block_c,
                "etags": etag_c,
                "etimes": etime_c,
                "btagtimes": btagtime_c,
            }
        )


def process_pac(
    prp_data: PreprocessedData,
    chan_phase: int,
    chan_amp: int,
    config: PacConfig,
    save_path: Path | str | None = PAC_DATA_BASE_PATH,
    n_chunks: int = 1,
    prefix: str = RATS_SAVEDATA_PREFIX,
) -> PacModel:
    """
    Run PAC analysis on preprocessed data, optionally splitting into chunks.

    Parameters
    ----------
    prp_data : PreprocessedData
    chan_phase, chan_amp : int
        Channel indices for phase and amplitude signals.
    config : PacConfig
    save_path : Path, str, optional
        Directory for saving per-chunk pickle files.
    n_chunks : int
        Number of time-chunks for memory-efficient processing.
    prefix : str
        Prefix for the subject save directory name.

    Returns
    -------
    PacModel
        Results aggregated across all chunks.
    """
    ts = perf_counter()

    n_chunks = max(1, n_chunks)
    data_phase = prp_data.data[:, chan_phase]
    data_amp = prp_data.data[:, chan_amp]
    save_dir = _prepare_save_directory(str(save_path), prp_data.metadata.ratnum, prefix)

    if n_chunks == 1:
        pac = compute_pac(
            data_phase, data_amp, prp_data.time, prp_data.metadata.srate, config
        )
        pac.tags = prp_data.tags
        pac.metadata = prp_data.metadata
        pac.prp_config = prp_data.prp_config
        if save_dir:
            save_pickle(
                pac.model_dump(),
                save_dir / f"{get_configs().PAC_CHUNK_FILE_PREFIX}0.pkl",
            )
        return pac

    phase_chunks = np.array_split(data_phase, n_chunks)
    amp_chunks = np.array_split(data_amp, n_chunks)
    tag_chunks_gen = _tags_split_generator(prp_data.tags, n_chunks)

    results: list[PacModel] = []
    for i, (ph, am, tags) in enumerate(zip(phase_chunks, amp_chunks, tag_chunks_gen)):
        logger.info(
            f"Calculating PAC in `{config.mode}` mode for Rat-{prp_data.metadata.ratnum} for chunk {i + 1}/{n_chunks}."
        )
        chunk = compute_pac(ph, am, prp_data.time, prp_data.metadata.srate, config)
        chunk.tags = tags
        chunk.metadata = prp_data.metadata
        chunk.prp_config = prp_data.prp_config
        if save_dir:
            save_pickle(
                chunk.model_dump(),
                save_dir / f"{get_configs().PAC_CHUNK_FILE_PREFIX}{i}.pkl",
            )
        results.append(chunk)

    aggregated = results[0].model_copy()
    aggregated.data = np.concatenate([r.data for r in results], axis=0)
    aggregated.tags = prp_data.tags
    aggregated.metadata = prp_data.metadata
    aggregated.prp_config = prp_data.prp_config
    if save_dir:
        save_json(config.model_dump(), save_dir.parent / get_configs().CONFIG_FILENAME)

    te = perf_counter()
    runtime = timedelta(seconds=te - ts)
    logger.info("Done PAC calculation! Execution time: %s", runtime)
    return aggregated


def _prepare_save_directory(
    save_path: str | None,
    ratnum: int | None,
    prefix: str,
) -> Path | None:
    if save_path is None:
        return None
    if ratnum is None:
        logger.warning(f"Unknown rat number — saving to {prefix}unknown.")
    path = Path(save_path)
    save_dir = (
        path.parent if path.is_file() else path
    ) / f"{prefix}{ratnum or 'unknown'}"
    if save_dir.exists():
        shutil.rmtree(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir
