from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from base import DynamicDataModelBase
from configs import get_configs
from preprocess import PreprocessedData
from utils.file_utils import read_json, save_json, save_pickle
from utils.path_utils import get_dir_list, get_file_list
from utils.str_utils import contains_numbers, extract_numbers

if TYPE_CHECKING:
    from repository import DataRepository

logger = logging.getLogger(__name__)

FRAGMENTED_LABELLERS = ["p1"]
OLD_STYLE_JSON_FILES = ["rat_5_p5.json"]
NBLOCKS_PERSESSION = 8
VIDEO_FRAME_RATE = 24.0039580995
DEFAULT_TAG_NUM = 100
DELAYS_PATH = "data/behavioral/raw/delays.csv"
BEHAVIORAL_LABEL_TAGS = {
    "rest": 0,
    "grooming": 1,
    "vigilant": 2,
    "non-locomotive": 3,
    "locomotive": 4,
    "digging": 5,
}
SUBJECT_LABELLERS = {1: 4, 2: 2, 3: 6, 4: 6, 5: 7, 6: 6, 7: 7}
EXCLUDING_RATS: list[int] = []

BEH_RAW_DATA_BASE_PATH = get_configs().BEH_RAW_DATA_BASE_PATH
BEH_PRP_DATA_BASE_PATH = get_configs().BEH_PRP_DATA_BASE_PATH
RATS_SAVEDATA_PREFIX = get_configs().RATS_SAVEDATA_PREFIX


class BehavioralRawData(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    data: pd.DataFrame
    ratnum: int
    labeller: int


class BehavioralData(DynamicDataModelBase):
    delay: np.ndarray = Field(default_factory=lambda: np.array([], dtype=np.float32))
    beh_label_tag: dict[str, int] = Field(
        default_factory=lambda: BEHAVIORAL_LABEL_TAGS.copy()
    )
    labellers: Sequence[int] = Field(default_factory=list)


class BehavioralDataPreprocessConfig(BaseModel):
    time_limits: tuple[float, float] | None = (-5, 36)


def get_rat_num(path: str | Path) -> list[int]:
    """Extract rat numbers from a filename formatted as *_{rat1}&{rat2}_*."""
    splitted = str(path).split("_")
    rats = splitted[1].split("&")
    return [int(ri) for ri in rats]


def get_rat_blocks_num(path: str | Path) -> dict[str, list[int]]:
    """Parse rat IDs and block numbers from a filename, returning them as a dict."""
    splitted = str(path).split("_")
    rats = splitted[1].split("&")

    ifnum_idx = [i for i, spl in enumerate(splitted[2:]) if contains_numbers(spl)]
    blocks = [splitted[2:][idx] for idx in ifnum_idx]
    blocks = [extract_numbers(s)[0] for s in blocks]
    blocks = list(map(int, blocks))

    return {"rats": list(map(int, rats)), "blocks": blocks}


def get_merged_blocks_json_data(
    list_of_files: list[str] | list[Path], nblocks_per_session: int = NBLOCKS_PERSESSION
) -> dict[int, list[dict]]:
    """Merge block JSON files from multiple paths into a single ordered list."""
    merged_video_label: dict[int, list[dict]] = {}
    for file in sorted(list_of_files):
        rat_block_info = get_rat_blocks_num(file)
        json_data: list[dict] = read_json(file)
        if not isinstance(json_data, list) or len(json_data) > 1:
            raise ValueError("Invalid json data.")

        ratnum = rat_block_info["rats"][0]
        block_idx = rat_block_info["blocks"][0] - 1

        rat_video_label = merged_video_label.get(ratnum)
        if not rat_video_label:
            merged_video_label[ratnum] = [{} for _ in range(nblocks_per_session)]
        merged_video_label[ratnum][block_idx] = json_data[0]

    return merged_video_label


def transform_video_labels(old_data) -> list[dict]:
    """Convert old-format annotation data into a flattened list with videoLabels."""
    new_data_list = []

    for old_item in old_data:
        try:
            if not old_item.get("annotations") or len(old_item["annotations"]) == 0:
                logger.warning(
                    "Skipping item with id %s: No annotations found.",
                    old_item.get("id"),
                )
                continue

            annotation = old_item["annotations"][0]

            new_item = {
                "video": old_item.get("data", {}).get("video"),
                "id": old_item.get("id"),
                "videoLabels": [],
                "annotator": annotation.get("completed_by"),
                "annotation_id": annotation.get("id"),
                "created_at": annotation.get("created_at"),
                "updated_at": annotation.get("updated_at"),
                "lead_time": annotation.get("lead_time"),
            }

            for result_item in annotation.get("result", []):
                if (
                    result_item.get("from_name") == "videoLabels"
                    and "value" in result_item
                ):
                    new_item["videoLabels"].append(result_item["value"])

            if new_item["video"]:
                new_data_list.append(new_item)
            else:
                logger.warning(
                    "Skipping item with id %s: Missing video data.", old_item.get("id")
                )

        except (KeyError, IndexError, TypeError) as e:
            logger.error(
                "Error processing item with id %s: %s. Skipping.", old_item.get("id"), e
            )
            continue

    return new_data_list


def get_df_video_labels(video_labels: list[dict], block_num: int) -> pd.DataFrame:
    """Convert video label annotations into a DataFrame with start/end times and labels."""
    df: pd.DataFrame = pd.DataFrame(video_labels)
    df["timelinelabels"] = df["timelinelabels"].str[0]
    df["start"] = df["ranges"].apply(lambda x: x[0]["start"] / VIDEO_FRAME_RATE)
    df["end"] = df["ranges"].apply(lambda x: x[0]["end"] / VIDEO_FRAME_RATE)
    df = df.loc[:, ["start", "end", "timelinelabels"]]
    df["block"] = block_num
    return df


def map_labels_to_tags(
    labels_df: pd.DataFrame, mapper_dict: dict[str, int] = BEHAVIORAL_LABEL_TAGS
) -> pd.DataFrame:
    """Map text labels to numeric tags using a mapping dictionary."""
    df = labels_df.copy()

    sorted_labels = sorted(mapper_dict.keys(), key=len, reverse=True)
    pattern = f"({'|'.join(map(re.escape, sorted_labels))})"

    extracted = df["timelinelabels"].str.extract(
        pattern, flags=re.IGNORECASE, expand=False
    )
    extracted_lower = extracted.str.lower()

    df["timelinelabels"] = extracted_lower.map(mapper_dict)

    if bool(df["timelinelabels"].isna().any()):
        raise ValueError("Some rows could not be mapped to a valid behavioral tag.")

    return df


def _normalize_delay(
    delay: Sequence[float] | np.ndarray | None, nblocks: int
) -> np.ndarray:
    """Return one delay value per block."""
    if delay is None:
        return np.zeros(nblocks, dtype=np.float32)

    delay_arr = np.asarray(delay, dtype=np.float32)
    if delay_arr.ndim != 1:
        raise ValueError("delay must be a 1D array-like sequence.")
    if len(delay_arr) != nblocks:
        raise ValueError(
            f"delay must have one value per block. Got {len(delay_arr)}, expected {nblocks}."
        )
    return delay_arr


def read_delays_data(delays_data_path: str | Path, ratnum: int) -> np.ndarray:
    """Read per-block delays from CSV for a given rat, sorted by block number."""
    df = pd.read_csv(delays_data_path)
    rat_df = df[df["Rat"] == ratnum].sort_values("Block")
    return rat_df["Delay(s)"].to_numpy(dtype=np.float32)  # type: ignore


def _get_nblocks(beh_raw_data: BehavioralRawData, lfp_data: PreprocessedData) -> int:
    """Infer block count from LFP metadata and behavioral labels."""
    lfp_nblocks = lfp_data.metadata.nblocks or 0
    block_values = beh_raw_data.data["block"].to_numpy()
    beh_nblocks = int(np.max(block_values)) if block_values.size else 0
    return max(lfp_nblocks, beh_nblocks)


def _continuous_block_tags(
    block_df: pd.DataFrame,
    frame_rate: float = VIDEO_FRAME_RATE,
    default_tag: int = DEFAULT_TAG_NUM,
) -> np.ndarray:
    """Expand interval labels for one block into a frame-rate behavioral tag vector."""
    if block_df.empty:
        return np.array([], dtype=np.uint16)

    end_values = block_df["end"].to_numpy(dtype=np.float64)
    block_end = float(np.max(end_values))
    n_frames = int(np.ceil(block_end * frame_rate))
    tags = np.full(n_frames, default_tag, dtype=np.uint16)

    block_df_iter = block_df.loc[:, ["start", "end", "timelinelabels"]].itertuples(
        index=False, name=None
    )
    for start, end, tag in block_df_iter:
        start_frame = max(0, int(np.floor(float(start) * frame_rate)))
        end_frame = max(start_frame, int(np.ceil(float(end) * frame_rate)))
        tags[start_frame:end_frame] = int(tag)

    # Nearest-neighbor fill for any remaining default-tagged frames
    if np.any(tags == default_tag):
        non_default = np.where(tags != default_tag)[0]
        default = np.where(tags == default_tag)[0]
        pos = np.searchsorted(non_default, default)
        left = np.maximum(0, pos - 1)
        right = np.where(pos == len(non_default), left, pos)
        left_dist = default - non_default[left]
        right_dist = non_default[right] - default
        nearest = np.where(left_dist <= right_dist, left, right)
        tags[default] = tags[non_default[nearest]]

    return tags


def _build_continuous_behavior_by_block(
    beh_raw_data: BehavioralRawData,
    nblocks: int,
    frame_rate: float = VIDEO_FRAME_RATE,
) -> list[np.ndarray]:
    """Build one continuous behavioral tag vector per block."""
    return [
        _continuous_block_tags(
            beh_raw_data.data.loc[beh_raw_data.data["block"] == block_idx],
            frame_rate=frame_rate,
        )
        for block_idx in range(1, nblocks + 1)
    ]


def _make_behavior_epoch_time(
    lfp_time: np.ndarray,
    frame_rate: float = VIDEO_FRAME_RATE,
    time_limits: tuple[float, float] | None = None,
) -> np.ndarray:
    """Create a behavioral epoch time vector from the LFP epoch limits or explicit time limits."""
    if time_limits is not None:
        start, stop = time_limits
        return np.arange(start, stop + 1 / frame_rate, 1 / frame_rate, dtype=np.float32)

    if lfp_time.size == 0:
        return np.array([], dtype=np.float32)

    start = float(lfp_time[0])
    stop = float(lfp_time[-1]) + 1 / frame_rate
    return np.arange(start, stop, 1 / frame_rate, dtype=np.float32)


def _sample_behavior_epoch(
    block_tags: np.ndarray,
    event_time: float,
    epoch_time: np.ndarray,
    frame_rate: float = VIDEO_FRAME_RATE,
    fill_tag: int = BEHAVIORAL_LABEL_TAGS["rest"],
) -> np.ndarray:
    """Sample one behavioral block vector around a block-relative event time."""
    sample_times = event_time + epoch_time
    sample_idx = np.round(sample_times * frame_rate).astype(np.int64)
    epoch = np.full(len(epoch_time), fill_tag, dtype=np.float32)

    try:
        valid = (sample_idx >= 0) & (sample_idx < len(block_tags))
        epoch[valid] = block_tags[sample_idx[valid]]
    except Exception:  # noqa: BLE001 - NaN epochs fall back to NaN-filled vector
        epoch = np.full(len(epoch_time), np.nan, dtype=np.float32)

    return epoch


def _epoch_behavioral_blocks(
    block_tags: Sequence[np.ndarray],
    event_blocks: np.ndarray,
    event_btagtimes: np.ndarray,
    epoch_time: np.ndarray,
    delay: np.ndarray,
    frame_rate: float = VIDEO_FRAME_RATE,
) -> np.ndarray:
    """Epoch per-block behavioral vectors using block-relative LFP event times."""
    epochs = np.zeros((len(event_btagtimes), len(epoch_time)), dtype=np.float32)

    for trial_idx, (block, event_time) in enumerate(zip(event_blocks, event_btagtimes)):
        block_idx = int(block) - 1
        if block_idx < 0 or block_idx >= len(block_tags):
            raise ValueError(f"Event block {block} is outside available blocks.")

        aligned_event_time = float(event_time) + float(delay[block_idx])
        epochs[trial_idx] = _sample_behavior_epoch(
            block_tags[block_idx],
            aligned_event_time,
            epoch_time,
            frame_rate=frame_rate,
        )

    return epochs


def create_behavioral_data_model(
    beh_raw_data: BehavioralRawData,
    lfp_repository: DataRepository,
    route: str = ".",
    delay: Sequence[float] | np.ndarray | None = None,
    frame_rate: float = VIDEO_FRAME_RATE,
    config: BehavioralDataPreprocessConfig | None = None,
) -> BehavioralData:
    """Create epoch-aligned behavioral data using LFP block-relative epoch tags."""
    if config is None:
        config = BehavioralDataPreprocessConfig()
    lfp_data = lfp_repository.get_single_data(beh_raw_data.ratnum, route=route)
    nblocks = _get_nblocks(beh_raw_data, lfp_data)
    delay_arr = _normalize_delay(delay, nblocks)

    if lfp_data.tags.btagtimes.size != lfp_data.tags.etags.size:
        raise ValueError("LFP tags.btagtimes must match the number of LFP epochs.")

    block_tags = _build_continuous_behavior_by_block(
        beh_raw_data,
        nblocks=nblocks,
        frame_rate=frame_rate,
    )

    # For testing (Temporary)
    # labeller = 7
    # ratnum = 7
    # if beh_raw_data.labeller == labeller and beh_raw_data.ratnum == ratnum:
    #     import matplotlib.pyplot as plt
    #
    #     repo = DataRepository("data/preprocessed")
    #     prp_data = repo.get_single_data(ratnum)
    #
    #     # print(rat1.tags.etags[rat1.tags.blocks == 1])
    #     # print(rat5.tags.etags[rat5.tags.blocks == 1])
    #
    #     # delay_cp = delay_arr.copy()
    #     # delay_cp = np.zeros_like(delay_arr)
    #
    #     fig, ax = plt.subplots(8, 1, figsize=(8, 8), layout="constrained")
    #     # for block_num in range(8):
    #     for block_num in range(8):
    #         tag_times = prp_data.tags.btagtimes
    #         # tag_times = tag_times[10 * block_num : 10 * (block_num + 1)]
    #         tag_times = tag_times[prp_data.tags.blocks == (block_num + 1)]
    #         # tag_times -= delay_cp[block_num]
    #
    #         tags = prp_data.tags.etags[prp_data.tags.blocks == (block_num + 1)]
    #
    #         time = np.arange(len(block_tags[block_num])) / VIDEO_FRAME_RATE
    #         ax[block_num].plot(time, block_tags[block_num])
    #         for tgtime, tag in zip(tag_times, tags):
    #             ax[block_num].axvline(tgtime, color="k", linestyle="--")
    #             y = ax[block_num].get_ylim()[1]
    #             ax[block_num].text(tgtime, y, tag)
    #             ax[block_num].set_ylabel(f"block {block_num + 1}")
    #             ax[block_num].autoscale(tight=True, axis="x")
    #     fig.suptitle(f"Labeller-Rat: {labeller}-{ratnum}")
    #     # plt.savefig("figures/behavioral_test/person_1.png", dpi=300)
    #     plt.show()

    # if beh_raw_data.labeller == 4 and beh_raw_data.ratnum == 1:
    #     import matplotlib.pyplot as plt
    #     block_num = 0
    #     tag_times = prp_data.tags.btagtimes
    #     tag_times = tag_times[8 * block_num : 8 * (block_num + 1)]
    #     tag_times -= 0.7
    #
    #     tags = prp_data.tags.etags
    #
    #     time = np.arange(len(block_tags[block_num])) / VIDEO_FRAME_RATE
    #     plt.plot(time, block_tags[block_num])
    #     for tgtime, tag in zip(tag_times, tags):
    #         plt.axvline(tgtime, color="k", linestyle="--")
    #         y = plt.gca().get_ylim()[1]
    #         plt.text(tgtime, y, tag)
    #     plt.show()

    epoch_time = _make_behavior_epoch_time(
        lfp_data.time, frame_rate=frame_rate, time_limits=config.time_limits
    )
    epoch_data = _epoch_behavioral_blocks(
        block_tags=block_tags,
        event_blocks=lfp_data.tags.blocks,
        event_btagtimes=lfp_data.tags.btagtimes,
        epoch_time=epoch_time,
        delay=delay_arr,
        frame_rate=frame_rate,
    )

    return BehavioralData(
        metadata=lfp_data.metadata,
        prp_config=lfp_data.prp_config,
        tags=lfp_data.tags,
        time=epoch_time,
        data=epoch_data,
        delay=delay_arr,
        beh_label_tag=BEHAVIORAL_LABEL_TAGS.copy(),
        labellers=[beh_raw_data.labeller],
    )


def _blocks_to_df(blocks: list[dict], block_num_start: int = 1) -> pd.DataFrame:
    """Convert a list of block dicts into a single DataFrame with mapped tags."""
    dfs = []
    for i, block in enumerate(blocks):
        video_labels = block.get("videoLabels", [])
        df = get_df_video_labels(video_labels, block_num=block_num_start + i)
        df = map_labels_to_tags(df)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def _extract_ratnum_from_video(video_path: str) -> int | None:
    """Extract rat number from a video path like '/data/upload/1/rat2_1.mp4', or None if not found."""
    match = re.search(r"rat(\d+)[_\-]", video_path)
    return int(match.group(1)) if match else None


def preprocess_json_data(
    json_data: list[dict],
    labeller: int,
    filename: str | None = None,
    nblocks_per_session: int = NBLOCKS_PERSESSION,
) -> list[BehavioralRawData]:
    """Process JSON data into BehavioralRawData objects for each rat."""
    if not json_data:
        return []

    has_ratnum_in_video = (
        _extract_ratnum_from_video(json_data[0].get("video", "")) is not None
    )

    if has_ratnum_in_video:
        rat_blocks: dict[int, list[dict]] = {}
        for item in json_data:
            video = item.get("video", "")
            ratnum = _extract_ratnum_from_video(video)
            assert ratnum is not None
            rat_blocks.setdefault(ratnum, []).append(item)

        result = []
        for ratnum, blocks in sorted(rat_blocks.items()):
            df = _blocks_to_df(blocks)
            result.append(BehavioralRawData(data=df, ratnum=ratnum, labeller=labeller))
        return result

    assert filename is not None
    ratnums = get_rat_num(filename)
    nrats = len(json_data) / nblocks_per_session
    if int(nrats) != nrats:
        raise ValueError("Invalid json data. Invalid number of blocks per session.")
    nrats = int(nrats)

    if len(ratnums) != nrats:
        raise ValueError(
            f"Rat count mismatch: filename has {len(ratnums)} rats "
            f"but data has {nrats} (expected {nrats * nblocks_per_session} blocks)."
        )

    result = []
    for rat_idx in range(nrats):
        blocks = json_data[
            rat_idx * nblocks_per_session : (rat_idx + 1) * nblocks_per_session
        ]
        df = _blocks_to_df(blocks)
        result.append(
            BehavioralRawData(data=df, ratnum=ratnums[rat_idx], labeller=labeller)
        )
    return result


def extract_labeller_id(dir_path: str | Path) -> int:
    """Extract labeller ID from a directory name like 'p1', 'p2', etc."""
    dir_name = Path(dir_path).name
    numbers = extract_numbers(dir_name)
    if not numbers:
        raise ValueError(
            f"Could not extract labeller ID from directory name: {dir_name}"
        )
    return int(numbers[0])


def get_behavioral_data(
    base_path: str,
    labeller_dir_prefix: str = get_configs().BEHAVIORAL_LABELLER_PREFIX,
    rats_dir_prefix: str = get_configs().RATS_SAVEDATA_PREFIX,
) -> list[BehavioralRawData]:
    """Load and preprocess behavioral data from all labeller directories."""
    labellers_dirs = get_dir_list(base_path, prefix=labeller_dir_prefix, abs_path=True)
    all_data = []

    for labeller_dir in labellers_dirs:
        labeller = extract_labeller_id(labeller_dir)
        list_of_files = get_file_list(
            path=labeller_dir,
            prefix=rats_dir_prefix,
            abs_path=True,
        )

        if Path(labeller_dir).name in FRAGMENTED_LABELLERS:
            json_data = get_merged_blocks_json_data(list_of_files=list_of_files)
            for jdat in json_data.values():
                preprocessed = preprocess_json_data(jdat, labeller=labeller)
                all_data.extend(preprocessed)
            continue

        for file in list_of_files:
            json_data = read_json(file)
            if Path(file).name.lower() in [f.lower() for f in OLD_STYLE_JSON_FILES]:
                json_data = transform_video_labels(json_data)
            preprocessed = preprocess_json_data(
                json_data, labeller=labeller, filename=Path(file).name
            )
            all_data.extend(preprocessed)

    return all_data


def _validate_merge_compatibility(
    model_a: BehavioralData,
    model_b: BehavioralData,
) -> None:
    """Check that two models have matching rat numbers and data dimensions."""
    if model_a.metadata.ratnum != model_b.metadata.ratnum:
        raise ValueError(
            f"Rat number mismatch: {model_a.metadata.ratnum} vs {model_b.metadata.ratnum}"
        )
    a_trials, a_times = model_a.data.shape[0], model_a.data.shape[-1]
    b_trials, b_times = model_b.data.shape[0], model_b.data.shape[-1]
    if a_trials != b_trials or a_times != b_times:
        raise ValueError(
            f"Data shape mismatch: {model_a.data.shape} vs {model_b.data.shape}"
        )


def _merge_data_arrays(
    data_a: np.ndarray,
    data_b: np.ndarray,
) -> np.ndarray:
    """Stack or concatenate two data arrays along the labeller axis (axis=1)."""
    if data_a.ndim == 2 and data_b.ndim == 2:
        return np.stack([data_a, data_b], axis=1)
    if data_a.ndim == 3 and data_b.ndim == 2:
        return np.concatenate([data_a, data_b[:, np.newaxis, :]], axis=1)
    if data_a.ndim == 2 and data_b.ndim == 3:
        return np.concatenate([data_a[:, np.newaxis, :], data_b], axis=1)
    return np.concatenate([data_a, data_b], axis=1)


def merge_behavioral_data_models(
    model_a: BehavioralData,
    model_b: BehavioralData,
) -> BehavioralData:
    """Merge two BehavioralDataModel objects from different labellers for the same rat.

    Stacks ``data`` along a new labeller dimension so the result has shape
    ``(ntrials, n_labellers, ntimes)`` and appends the labeller ids.
    """
    _validate_merge_compatibility(model_a, model_b)
    merged_data = _merge_data_arrays(model_a.data, model_b.data)

    return BehavioralData(
        metadata=model_a.metadata,
        prp_config=model_a.prp_config,
        tags=model_a.tags,
        time=model_a.time,
        data=merged_data,
        delay=model_a.delay,
        beh_label_tag=model_a.beh_label_tag,
        labellers=list(model_a.labellers) + list(model_b.labellers),
    )


def _group_models_by_rat(
    models: list[BehavioralData],
) -> dict[int, list[BehavioralData]]:
    """Group behavioral data models by rat number."""
    grouped: dict[int, list[BehavioralData]] = defaultdict(list)
    for model in models:
        ratnum = model.metadata.ratnum
        if ratnum is None:
            raise ValueError("Cannot merge models with unknown rat number.")
        grouped[ratnum].append(model)
    return grouped


def merge_behavioral_data_models_by_rat(
    models: list[BehavioralData],
) -> list[BehavioralData]:
    """Group models by rat number and merge each group across labellers."""
    grouped = _group_models_by_rat(models)

    merged: list[BehavioralData] = []
    for ratnum in sorted(grouped):
        group = grouped[ratnum]
        result = group[0]
        for other in group[1:]:
            result = merge_behavioral_data_models(result, other)
        if result.data.ndim == 2:
            result = result.model_copy(
                deep=True,
                update={"data": result.data[:, np.newaxis, :]},
            )
        merged.append(result)

    return merged


def preprocess_behavioral_data(
    prp_repo: DataRepository,
    config: BehavioralDataPreprocessConfig | None = None,
    raw_data_base_path: str = BEH_RAW_DATA_BASE_PATH,
    delays_data_path: str | None = DELAYS_PATH,
    destination_path: str | None = BEH_PRP_DATA_BASE_PATH,
    data_prefix: str = RATS_SAVEDATA_PREFIX,
    prp_route: str = ".",
) -> None:
    logger.debug("Loading and preprocessing raw behavioral data.")
    if config is None:
        config = BehavioralDataPreprocessConfig()

    beh_raw_list = get_behavioral_data(base_path=raw_data_base_path)
    if not beh_raw_list:
        raise RuntimeError("No behavioral data found.")

    beh_data = []
    for beh_raw in beh_raw_list:
        labeller = SUBJECT_LABELLERS.get(beh_raw.ratnum)
        if beh_raw.ratnum in EXCLUDING_RATS or (
            labeller and beh_raw.labeller != labeller
        ):
            continue

        prp_data = prp_repo.get_single_data(beh_raw.ratnum, route=prp_route)
        delay = (
            read_delays_data(delays_data_path, beh_raw.ratnum)
            if delays_data_path is not None
            else np.zeros(prp_data.metadata.nblocks, dtype=np.float32)
        )
        delay -= 1

        beh_data.append(
            create_behavioral_data_model(
                beh_raw_data=beh_raw,
                lfp_repository=prp_repo,
                delay=delay,
                config=config,
            )
        )
    beh_data = merge_behavioral_data_models_by_rat(beh_data)

    if not destination_path:
        return

    for bdat in beh_data:
        ratnum = bdat.metadata.ratnum
        save_path = Path(destination_path) / f"{data_prefix}{ratnum}.pkl"
        save_pickle(bdat, save_path)

        assert bdat.prp_config is not None
        config_json = bdat.prp_config.model_copy(update={"bad_epochs": []}).model_dump()
        config_json["beh_prp_config"] = config.model_dump()
        save_json(
            config_json,
            Path(destination_path) / get_configs().CONFIG_FILENAME,
        )


# For testing (Temporary)
if __name__ == "__main__":
    from repository import DataRepository

    repo = DataRepository("data/preprocessed")
    config = BehavioralDataPreprocessConfig()
    preprocess_behavioral_data(
        prp_repo=repo, config=config, delays_data_path=None, destination_path=None
    )
