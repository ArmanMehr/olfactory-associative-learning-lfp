from collections.abc import Sequence
from logging import getLogger
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from base import SubjectMetadata
from configs import get_configs
from utils.file_utils import save_pickle
from utils.path_utils import get_dir_list

logger = getLogger(__name__)


class RawData(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    data: np.ndarray
    tags: np.ndarray
    btags: list[np.ndarray] = Field(default_factory=list)
    time: np.ndarray
    metadata: SubjectMetadata


def _get_fallback_channels(nch: int) -> list[str]:
    return [f"ch-{i}" for i in range(nch)]


def read_neural_data(
    file_path: str | Path,
    save_path: str | None = None,
    ratnum: int | None = None,
    channels: Sequence[str] | None = get_configs().CHANNELS_NAME,
) -> RawData:
    """Read neural data from binary files and return as RawData object."""
    file_path = Path(file_path)
    info_path = file_path / get_configs().INFO_FILE_NAME

    data_files = sorted(
        [
            f
            for f in file_path.iterdir()
            if f.name.startswith(get_configs().DATA_FILE_NAME)
        ]
    )

    if not data_files:
        raise FileNotFoundError(f"No data files found in {file_path}")

    with open(info_path, "r") as fid:
        lines = fid.readlines()

    sample_rate: int = int(lines[1].split()[1])
    resolution: int = int(lines[3].split()[1])
    channel_count: int = len(lines) - 10

    channel_data: list[np.ndarray] = []
    digital_byte: list[np.ndarray] = []

    bytes_per_sample = resolution // 8
    stride = channel_count * bytes_per_sample + 1

    for data_file in data_files:
        with open(data_file, "rb") as f:
            data = np.fromfile(f, dtype=np.uint8)

        data = data[: len(data) - len(data) % stride]
        num_samples = len(data) // stride

        part_channel_data = np.zeros((num_samples, channel_count), dtype=np.float64)
        part_digital_byte = np.zeros((num_samples, 1), dtype=np.uint8)

        for j in range(0, channel_count * bytes_per_sample, bytes_per_sample):
            channel_idx = j // bytes_per_sample

            if resolution == 16:
                part_channel_data[:, channel_idx] = (
                    data[j::stride].astype(np.uint16) * 256 + data[j + 1 :: stride]
                )
            elif resolution == 24:
                part_channel_data[:, channel_idx] = (
                    data[j::stride].astype(np.uint32) * 65536
                    + data[j + 1 :: stride].astype(np.uint32) * 256
                    + data[j + 2 :: stride]
                )
            else:
                raise ValueError(f"Unsupported resolution: {resolution}")

        part_digital_byte[:, 0] = data[channel_count * bytes_per_sample :: stride]

        channel_data.append(part_channel_data)
        digital_byte.append(part_digital_byte)

    channel_data_array = np.vstack(channel_data)
    digital_byte_array = np.vstack(digital_byte)

    threshold = 2 ** (resolution - 1)
    channel_data_array[channel_data_array > threshold] -= 2**resolution
    channel_data_array: np.ndarray = 8 * channel_data_array / (2**resolution)

    time: np.ndarray = np.arange(channel_data_array.shape[0]) / sample_rate

    nch = channel_data_array.shape[1]
    if not channels:
        channels = _get_fallback_channels(nch)

    metadata = SubjectMetadata(
        ratnum=ratnum,
        srate=sample_rate,
        channels=channels,
        session_time=float(time[-1]),
        nch=nch,
        nblocks=0,
    )

    raw_data = RawData(
        data=channel_data_array.T,
        tags=digital_byte_array,
        btags=[digital_byte_array],
        time=time,
        metadata=metadata,
    )

    if save_path:
        save_pickle(raw_data.model_dump(), save_path)

    return raw_data


def read_blocks_data(
    file_path: str | Path,
    prefix: str = "block_",
    save_path: str | None = None,
    ratnum: int | None = None,
    channels: Sequence[str] | None = None,
) -> RawData:
    """
    Read and concatenate neural data from multiple block folders.

    Args:
        file_path: Path to directory containing block folders
        keyword: Keyword to identify block folders
        ifsave: Whether to save the concatenated data as pickle

    Returns:
        RawData object with concatenated data from all blocks
    """
    file_path = str(file_path)

    # Find all block folders
    block_folders = get_dir_list(file_path, prefix=prefix)
    block_folders = [Path(file_path) / f for f in block_folders]

    if not block_folders:
        raise FileNotFoundError(
            f"No folders containing '{prefix}' found in {file_path}"
        )

    block_folders.sort()

    data_blocks: list[np.ndarray] = []
    tags_blocks: list[np.ndarray] = []
    blocks_duration: list[float] = []

    sample_rate: float = 0

    logger.info(f"Reading raw data in all blocks in {file_path}")
    for folder in block_folders:
        raw_data = read_neural_data(folder)
        data_blocks.append(raw_data.data)
        tags_blocks.append(raw_data.tags)
        blocks_duration.append(raw_data.metadata.session_time)

        if not sample_rate:
            sample_rate = raw_data.metadata.srate

    if not sample_rate:
        raise ValueError("Missing sample rate from data")

    concatenated_data = np.concatenate(data_blocks, axis=1)
    concatenated_tags = np.concatenate(tags_blocks, axis=0)

    time = np.arange(concatenated_data.shape[1]) / sample_rate

    nch = concatenated_data.shape[0]
    if not channels:
        channels = _get_fallback_channels(nch)

    metadata = SubjectMetadata(
        ratnum=ratnum,
        srate=sample_rate,
        channels=channels,
        session_time=float(time[-1]),
        nch=nch,
        nblocks=len(block_folders),
    )

    combined_raw_data = RawData(
        data=concatenated_data,
        tags=concatenated_tags,
        btags=tags_blocks,
        time=time,
        metadata=metadata,
    )

    if save_path:
        save_pickle(combined_raw_data.model_dump(), save_path)

    return combined_raw_data
