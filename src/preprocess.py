import ast
from collections.abc import Sequence
from fractions import Fraction
from logging import getLogger
from pathlib import Path

import numpy as np
import scipy as sp
from scipy.stats import zscore

from base import DynamicDataModelBase, EpochTags, PreprocessConfig
from configs import get_configs
from read import RawData, get_dir_list, read_blocks_data, save_pickle
from utils.file_utils import save_json
from utils.str_utils import find_num_after_str

PRP_DATA_BASE_PATH = get_configs().PRP_DATA_BASE_PATH
RATS_SAVEDATA_PREFIX = get_configs().RATS_SAVEDATA_PREFIX

logger = getLogger(__name__)


class PreprocessedData(DynamicDataModelBase):
    pass


def fix_channels(raw_data: RawData) -> RawData:
    """
    Hard-coded preprocessing step for correcting channel assignments.

    Channel 2 was expected to correspond to the Lateral Posterior
    Thalamus. However, in rats 4, 6, and 7, we found that this channel
    was instead located in the Hippocampus. For those rats, channel 1
    is replaced with channel 2.

    After correction, only channels [0, 2, 3] are retained.
    """
    raw_data_new = raw_data.model_copy(deep=True)

    if raw_data.metadata.ratnum in get_configs().RATNUMS_TO_FIX_CHANNELS:
        raw_data_new.data[0] = raw_data_new.data[1]

    channels_index = [0, 2, 3]

    raw_data_new.data = raw_data_new.data[channels_index]
    raw_data_new.metadata.channels = tuple(
        raw_data_new.metadata.channels[i] for i in channels_index
    )
    raw_data_new.metadata.nch = 3

    return raw_data_new


def signal_filter(
    data: np.ndarray,
    sample_rate: float,
    filter_order: int,
    freq_range: tuple[float | None, float | None],
    band_stop: bool = False,
    axis: int = -1,
) -> np.ndarray:
    """
    Apply Butterworth filter to signal data.

    Parameters
    ----------
    data : np.ndarray
        Input signal data
    sample_rate : float
        Sampling frequency in Hz
    filter_order : int
        Order of the Butterworth filter
    freq_range : tuple[float | None, float | None]
        (low_cutoff, high_cutoff) frequencies in Hz. None values indicate:
        - (None, high): highpass filter with cutoff at high
        - (low, None): lowpass filter with cutoff at low
        - (low, high): bandpass or bandstop filter
    band_stop : bool, default=False
        If True, use bandstop filter instead of bandpass
    axis : int, default=-1
        Axis along which to apply the filter

    Returns
    -------
    np.ndarray
        Filtered signal data
    """
    low, high = freq_range
    nyquist = sample_rate / 2

    if low is None and high is None:
        raise ValueError("At least one cutoff frequency must be specified")

    if low is None:
        if high >= nyquist:  # type: ignore
            raise ValueError(
                f"Highpass cutoff ({high} Hz) must be < Nyquist ({nyquist} Hz)"
            )
        cutoff = high
        btype = "highpass"
    elif high is None:
        if low >= nyquist:
            raise ValueError(
                f"Lowpass cutoff ({low} Hz) must be < Nyquist ({nyquist} Hz)"
            )
        cutoff = low
        btype = "lowpass"
    else:
        if low >= nyquist or high >= nyquist:
            raise ValueError(f"Cutoff frequencies must be < Nyquist ({nyquist} Hz)")
        if low >= high:
            raise ValueError(f"Low cutoff ({low} Hz) must be < high cutoff ({high} Hz)")
        cutoff = [low, high]
        btype = "bandstop" if band_stop else "bandpass"

    normalized_cutoff = np.array(cutoff) / nyquist
    b, a = sp.signal.butter(filter_order, normalized_cutoff, btype=btype)
    return sp.signal.filtfilt(b, a, data, axis=axis)


def downsample_data(
    data: np.ndarray,
    original_rate: float,
    target_rate: float,
    filter_order: int = 8,
    axis: int = -1,
    cutoff_fraction: float = 0.9,
    t_start: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Downsample signal data using anti-aliasing filter and polyphase resampling.

    Parameters
    ----------
    data : np.ndarray
        Input signal data
    original_rate : float
        Original sampling frequency in Hz
    target_rate : float
        Target sampling frequency in Hz (must be <= original_rate)
    filter_order : int, default=8
        Order of the Butterworth anti-aliasing filter
    axis : int, default=-1
        Axis along which to perform resampling
    cutoff_fraction : float, default=0.9
        Fraction of Nyquist frequency to use as filter cutoff
    t_start : float, default=0.0
        Start time in seconds for the output time array

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (resampled_data, time_array) where time_array corresponds to the
        resampled data points

    Raises
    ------
    ValueError
        If target_rate exceeds original_rate
    """
    if target_rate == original_rate:
        time = t_start + np.arange(data.shape[axis]) / original_rate
        return data, time

    if target_rate > original_rate:
        raise ValueError("Target rate cannot exceed original rate for downsampling.")

    nyquist_target = target_rate / 2
    cutoff = cutoff_fraction * nyquist_target

    filtered = signal_filter(
        data, original_rate, filter_order, (None, cutoff), axis=axis
    )

    try:
        up = int(target_rate)
        down = int(original_rate)
        ratio = Fraction(up, down)
    except (ValueError, TypeError):
        ratio = Fraction(target_rate / original_rate).limit_denominator(10000)

    resampled = sp.signal.resample_poly(
        filtered, ratio.numerator, ratio.denominator, axis=axis
    )

    new_time = t_start + np.arange(resampled.shape[axis]) / target_rate
    return resampled, new_time


def extract_tags(raw_data: RawData) -> EpochTags:
    """Extract event times and tags from raw data."""
    tags = np.ravel(raw_data.tags).astype(np.int16)
    target_tags = np.unique(tags)
    target_tags = target_tags[target_tags != 0]

    event_idx = np.where(np.diff(tags) > 0)[0] + 1
    mask = np.isin(tags[event_idx], target_tags)

    etags_masked = tags[event_idx][mask]
    etimes_masked = raw_data.time[event_idx][mask]
    trials = np.arange(1, len(etags_masked) + 1)

    return EpochTags(
        trials=trials,
        etags=etags_masked,
        etimes=etimes_masked,
        btagtimes=np.zeros(len(etags_masked), dtype=np.float32),
        blocks=np.zeros(len(etags_masked)),
    )


def _mask_events(events: EpochTags, target_tags: Sequence[int]) -> EpochTags:
    mask = np.isin(events.etags, target_tags)
    events_new = events.model_copy(deep=True)
    events_new.etimes = events.etimes[mask]
    events_new.etags = events.etags[mask]
    events_new.btagtimes = events.btagtimes[mask]
    events_new.trials = np.arange(1, len(events_new.etags) + 1)
    return events_new


def _extract_btagtimes(
    btags: Sequence[np.ndarray],
    target_tags: Sequence[int],
    srate: float,
) -> np.ndarray:
    btagtimes: list[np.ndarray] = []

    for block_tags in btags:
        block_tags = np.ravel(block_tags).astype(np.int16)
        event_idx = np.where(np.diff(block_tags) > 0)[0] + 1
        mask = np.isin(block_tags[event_idx], target_tags)
        btagtimes.append((event_idx[mask] / srate).astype(np.float32))

    if not btagtimes:
        return np.array([], dtype=np.float32)

    return np.concatenate(btagtimes)


def _extract_blocks(
    events: EpochTags,
    target_tags: Sequence[int],
    block_init_tag: int = get_configs().BLOCK_INIT_TAG,
) -> EpochTags:
    events_new = events.model_copy(deep=True)

    blocks = []
    counter = 0
    for tag in events_new.etags:
        if tag == block_init_tag:
            counter += 1
            continue
        if tag not in target_tags:
            continue
        blocks.append(counter)

    events_new.blocks = np.array(blocks, dtype=np.uint16)
    return events_new


def create_epochs(
    data: np.ndarray,
    time: np.ndarray,
    srate: float,
    events: EpochTags,
    target_tags: Sequence[int],
    time_window: tuple[float, float],
    btags: Sequence[np.ndarray] = (),
    btag_srate: float | None = None,
) -> tuple[np.ndarray, np.ndarray, EpochTags]:
    """Create epochs around specified events."""
    if events.etimes.size == 0 or len(target_tags) == 0:
        logger.warning("No events found for epoching")
        return data, time, events

    events_new = _extract_blocks(events, target_tags)
    events_new = _mask_events(events_new, target_tags)
    events_new.btagtimes = _extract_btagtimes(
        btags, target_tags, btag_srate if btag_srate is not None else srate
    )

    if len(events_new.btagtimes) != len(events_new.etags):
        raise ValueError("btagtimes must match the number of epochs")

    event_samples = np.round(events_new.etimes * srate).astype(np.int32)

    start_offset = int(time_window[0] * srate)
    end_offset = int((time_window[1] - 1 / srate) * srate)
    n_samples = end_offset - start_offset + 1

    n_channels = data.shape[0]
    n_epochs = len(event_samples)

    epochs = np.zeros((n_epochs, n_channels, n_samples), dtype=np.float32)

    for i, sample in enumerate(event_samples):
        start_idx = sample + start_offset
        end_idx = sample + end_offset + 1
        epochs[i] = data[:, start_idx:end_idx]

    epoch_time = np.arange(time_window[0], time_window[1], 1 / srate, dtype=np.float32)

    return epochs, epoch_time, events_new


def remove_bad_epochs(
    epoch_data: np.ndarray, events: EpochTags, bad_epochs: Sequence[int]
) -> tuple[np.ndarray, EpochTags]:
    events_new = events.model_copy(deep=True)
    bad_epochs = [idx - 1 for idx in bad_epochs]

    epoch_data_clean = np.delete(epoch_data, bad_epochs, axis=0)
    events_new.trials = np.delete(events_new.trials, bad_epochs, axis=0)
    events_new.etags = np.delete(events_new.etags, bad_epochs, axis=0)
    events_new.blocks = np.delete(events_new.blocks, bad_epochs, axis=0)
    events_new.etimes = np.delete(events_new.etimes, bad_epochs, axis=0)
    events_new.btagtimes = np.delete(events_new.btagtimes, bad_epochs, axis=0)

    return epoch_data_clean, events_new


def preprocess(
    raw_data: RawData, config: PreprocessConfig | None = None
) -> PreprocessedData:
    """Run complete preprocessing pipeline."""
    if config is None:
        config = PreprocessConfig()
    raw_data_new = raw_data.model_copy(deep=True)

    if config.fix_channels:
        logger.info("Fixing channels...")
        raw_data_new = fix_channels(raw_data_new)

    logger.info("Extracting events based on target tags...")
    events = extract_tags(raw_data)

    logger.info(f"Downsampling data to {config.target_rate} Hz...")
    resampled_data, resampled_time = downsample_data(
        raw_data_new.data,
        raw_data.metadata.srate,
        config.target_rate,
        config.filter_order,
    )
    raw_data_new.metadata.srate = config.target_rate

    logger.info(f"Applying bandpass filter {config.filter_frange} Hz...")
    filtered_data = signal_filter(
        resampled_data,
        config.target_rate,
        config.filter_order,
        config.filter_frange,
    )

    logger.info("Creating epochs...")
    epoch_data, epoch_time, events = create_epochs(
        filtered_data,
        resampled_time,
        config.target_rate,
        events,
        config.target_tags,
        config.epoch_timewin,
        raw_data.btags,
        raw_data.metadata.srate,
    )

    if config.bad_epochs:
        logger.info("Removing bad epochs...")
        epoch_data, events = remove_bad_epochs(
            epoch_data=epoch_data, events=events, bad_epochs=config.bad_epochs
        )

    if config.zscore:
        logger.info("Z-Score trials...")
        epoch_data = zscore(epoch_data, axis=-1)

    return PreprocessedData(
        metadata=raw_data_new.metadata,
        data=epoch_data,
        time=epoch_time,
        tags=events,
        prp_config=config,
    )


def get_bad_epochs(
    bad_epochs_main_path: str | Path | None = None,
    bad_epochs_dir_prefix: str = RATS_SAVEDATA_PREFIX,
) -> dict[int, list[int]]:
    bad_epochs_main_path = (
        Path(bad_epochs_main_path) if bad_epochs_main_path is not None else None
    )

    if not bad_epochs_main_path:
        return {}

    bad_epochs: dict[int, list[int]] = {}
    for file in bad_epochs_main_path.iterdir():
        if not file.is_file():
            continue
        if file.suffix != ".txt":
            logger.warning("The files in bad epochs main path must be .txt format.")
            continue

        ratnum = find_num_after_str(file.stem, bad_epochs_dir_prefix)
        with open(file, "r") as f:
            content = f.read()
        try:
            content = ast.literal_eval(content)
            if not isinstance(content, list) or not all(
                isinstance(element, int) for element in content
            ):
                logger.warning(
                    "Unknown format for bad epochs. It must be list of integers"
                )
                bad_epochs[ratnum] = []
                continue
            bad_epochs[ratnum] = content
        except Exception as e:  # noqa: BLE001 - skip files that fail to parse
            logger.warning(
                f"Couldn't extract bad epochs from this file: {file!s}: {e}"
            )
    return bad_epochs


def preprocess_all_data(
    main_path: str | Path,
    config: PreprocessConfig,
    destination_path: str | Path = PRP_DATA_BASE_PATH,
    bad_epochs_main_path: str | Path | None = None,
    data_dir_prefix: str = RATS_SAVEDATA_PREFIX,
    bad_epochs_dir_prefix: str = RATS_SAVEDATA_PREFIX,
) -> None:
    main_path = str(main_path)
    destination_path = Path(destination_path)

    rat_dirs = get_dir_list(path=main_path, prefix=data_dir_prefix)
    rat_dirs = [Path(main_path) / rdir for rdir in rat_dirs]

    bad_epochs = get_bad_epochs(bad_epochs_main_path, bad_epochs_dir_prefix)
    for rdir in rat_dirs:
        ratnum = find_num_after_str(rdir.stem, data_dir_prefix)

        try:
            channels = get_configs().CHANNELS_NAME
        except Exception:  # noqa: BLE001 - fall back to default channels on config error
            channels = None
        raw_data = read_blocks_data(rdir, ratnum=ratnum, channels=channels)

        config.bad_epochs = bad_epochs.get(ratnum, [])
        prp_data = preprocess(raw_data=raw_data, config=config)

        save_path = destination_path / f"{rdir.stem}.pkl"
        save_pickle(prp_data.model_dump(), save_path=save_path)

    save_json(
        config.model_copy(update={"bad_epochs": []}).model_dump(),
        destination_path / get_configs().CONFIG_FILENAME,
    )
