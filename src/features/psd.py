from typing import ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy import signal

from base import DynamicDataModelBase
from preprocess import PreprocessedData
from utils.slice_utils import limit_array


class WelchConfig(BaseModel):
    window_duration: float = 1.0
    overlap_ratio: float = 0.0
    window: str | tuple = "hann"
    nfft: int | None = 4096
    freq_limits: tuple[float, float] | None = None
    relative_psd: bool = False


class PsdData(DynamicDataModelBase):
    model_config: ClassVar[ConfigDict] = {"arbitrary_types_allowed": True}

    freqs: np.ndarray
    config: WelchConfig


def calculate_welch_psd(
    data: np.ndarray,
    fs: float,
    config: WelchConfig,
    axis: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 <= config.overlap_ratio < 1.0):
        raise ValueError("overlap_ratio must be >= 0.0 and < 1.0")

    nperseg = round(config.window_duration * fs)
    if nperseg <= 0:
        raise ValueError("window_duration must result in at least 1 sample")

    noverlap = round(nperseg * config.overlap_ratio)

    frequencies, psd = signal.welch(
        data,
        fs=fs,
        window=config.window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=config.nfft,
        axis=axis,
    )

    if config.freq_limits is not None:
        psd, frequencies = limit_array(psd, frequencies, config.freq_limits, axis=axis)

    if config.relative_psd:
        psd = psd / psd.sum(axis=axis, keepdims=True)

    return frequencies, psd


def compute_psd(prp_data: PreprocessedData, config: WelchConfig) -> PsdData:
    frequencies, psd = calculate_welch_psd(
        prp_data.data, prp_data.metadata.srate, config, axis=-1
    )
    return PsdData(
        data=psd,
        freqs=frequencies,
        tags=prp_data.tags,
        config=config,
        metadata=prp_data.metadata,
        prp_config=prp_data.prp_config,
    )
