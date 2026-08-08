from collections.abc import Sequence
from logging import getLogger
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import pywt
from pydantic import BaseModel, ConfigDict
from scipy.signal import spectrogram

from base import DynamicDataModelBase
from configs import get_configs
from preprocess import PreprocessedData
from utils.file_utils import save_json, save_pickle
from utils.slice_utils import limit_array

logger = getLogger(__name__)

SPC_DATA_BASE_PATH = get_configs().SPC_DATA_BASE_PATH
RATS_SAVEDATA_PREFIX = get_configs().RATS_SAVEDATA_PREFIX


class WaveletConfig(BaseModel):
    frange: Sequence[float] | None = None
    fres: int = 1
    method: str = "fft"
    wavelet: str = "cmorl1.5-1.0"


class SpectrogramConfig(BaseModel):
    twin: float = 0.5
    tovp: float = 0.9
    tlim: tuple[float, float] | None = None
    flim: tuple[float, float] | None = None
    window: Literal["boxcar", "hamming"] = "boxcar"
    nfft: int | None = 4096
    mode: str = "psd"
    causal_window: bool = True


class SpectrogramData(DynamicDataModelBase):
    model_config: ClassVar[ConfigDict] = {"arbitrary_types_allowed": True}

    freqs: np.ndarray
    config: SpectrogramConfig


def compute_scales(
    sf: float,
    fres: int = 1,
    frange: Sequence[float] | None = None,
    wavelet: str = "cmorl1.5-1.0",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute CWT scales and corresponding frequencies for a given sampling frequency."""
    if frange is None:
        frange = (1.0, sf / 2.0)

    freqs = np.arange(frange[0], frange[1], 1 / fres)
    scales = pywt.frequency2scale(wavelet, freqs / sf)
    return scales, freqs


def cwt(
    data: np.ndarray,
    sf: float,
    config: WaveletConfig | None = None,
    axis: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply Continuous Wavelet Transform to a signal.

    Parameters
    ----------
    data : np.ndarray
        Input signal(s), 1D or ND. Time axis specified by `axis`.
    sf : float
        Sampling frequency in Hz.
    config : WaveletConfig, optional
        Wavelet parameters. Defaults to WaveletConfig().
    axis : int
        Time axis of `data`.

    Returns
    -------
    freqs : np.ndarray, shape (n_freqs,)
    tfd : np.ndarray, shape (n_freqs, ..., n_time)
    """
    config = config or WaveletConfig()
    scales, freqs = compute_scales(sf, config.fres, config.frange, config.wavelet)
    tfd, _ = pywt.cwt(
        data,
        scales=scales,
        wavelet=config.wavelet,
        sampling_period=1 / sf,
        method=config.method,
        axis=axis,
    )
    return freqs, tfd


def compute_spectrogram(prp_data: PreprocessedData, config: SpectrogramConfig):
    nperseg = round(config.twin * prp_data.metadata.srate)
    noverlap = round(nperseg * config.tovp)

    data = prp_data.data
    time_data = prp_data.time
    if config.tlim is not None:
        data, time_data = limit_array(data, time_data, limits=config.tlim, axis=-1)

    freqs, time, data = spectrogram(
        data,
        fs=prp_data.metadata.srate,
        window=config.window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=config.nfft,
        axis=-1,
        mode=config.mode,
    )

    time += time_data[0]
    if config.causal_window:
        time += config.twin / 2

    if config.flim is not None:
        data, freqs = limit_array(data, arr_tolimit=freqs, limits=config.flim, axis=-2)

    return SpectrogramData(
        data=data,
        time=time,
        freqs=freqs,
        tags=prp_data.tags,
        config=config,
        metadata=prp_data.metadata,
        prp_config=prp_data.prp_config,
    )


def process_spectrogram(
    prp_data: PreprocessedData,
    config: SpectrogramConfig,
    destination_path: Path | str = SPC_DATA_BASE_PATH,
    prefix: str = RATS_SAVEDATA_PREFIX,
) -> SpectrogramData:
    logger.info(f"Calculating spectrogram for Rat-{prp_data.metadata.ratnum}")
    destination_path = Path(destination_path)

    spow = compute_spectrogram(prp_data, config)
    save_pickle(
        spow.model_dump(),
        destination_path / f"{prefix}{prp_data.metadata.ratnum}.pkl",
    )
    save_json(config.model_dump(), destination_path / get_configs().CONFIG_FILENAME)
    return spow


def compute_spectrogram_erp(
    prp_data: PreprocessedData,
    config: SpectrogramConfig,
):
    nperseg = round(config.twin * prp_data.metadata.srate)
    noverlap = round(nperseg * config.tovp)

    data = prp_data.data.mean(axis=0)

    time_data = prp_data.time
    if config.tlim is not None:
        data, time_data = limit_array(data, time_data, limits=config.tlim, axis=-1)

    freqs, time, data = spectrogram(
        data,
        fs=prp_data.metadata.srate,
        window=config.window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=config.nfft,
        axis=-1,
        mode=config.mode,
    )

    time += time_data[0]
    if config.causal_window:
        time += config.twin / 2

    if config.flim is not None:
        data, freqs = limit_array(data, arr_tolimit=freqs, limits=config.flim, axis=-2)

    return SpectrogramData(
        data=data,
        time=time,
        freqs=freqs,
        tags=prp_data.tags,
        config=config,
        metadata=prp_data.metadata,
        prp_config=prp_data.prp_config,
    )
