import re
import shutil
from logging import getLogger
from pathlib import Path
from typing import TypedDict

import numpy as np
from scipy.io import loadmat

from base import EpochTags, SubjectMetadata
from configs import get_configs
from features.pac import PacConfig, PacModel, _tags_split_generator
from repository import DataRepository
from setup_logging import setup_logging
from utils.file_utils import save_json, save_pickle

FILENAME_RE = re.compile(r"PACTFD_Rat(\d+)_S(\d+)_([A-Za-z]+)_ENT(-?\d+)\.mat$")
BASE_RATNUM = 8
N_BLOCKS = 8
NTR_PERBLOCK = 10
MS_TO_S = 1e-3
DEFAULT_SRATE = 2000.0
DEFAULT_NBINS = 9
FIXED_CHANNELS: list[int] = [0, 2, 3]


logger = getLogger(__name__)

GroupKey = tuple[int, int, int]


class PacInfo(TypedDict):
    method: str
    fres: float
    twin: float
    tovp: float
    fph: np.ndarray
    famp: np.ndarray


def _parse_filename(path: Path) -> tuple[int, int, str, int] | None:
    match = FILENAME_RE.search(path.name)
    if not match:
        return None
    rat, session, event_name, entstage = match.groups()
    return int(rat), int(session), event_name, int(entstage)


def discover_groups(
    mat_dir: Path | str, event_tags: dict[str, int]
) -> dict[GroupKey, dict[int, Path]]:
    groups: dict[GroupKey, dict[int, Path]] = {}
    for path in Path(mat_dir).glob("PACTFD_*.mat"):
        parsed = _parse_filename(path)
        if parsed is None:
            continue
        rat, session, event_name, entstage = parsed
        if event_name not in event_tags:
            continue
        key = (rat, session, entstage)
        groups.setdefault(key, {})[event_tags[event_name]] = path
    return groups


class LegacyPacBackend:
    def __init__(self, path: Path):
        self._pac = loadmat(path, variable_names=["PAC"])["PAC"]
        light = loadmat(
            path,
            variable_names=["fphvec", "fampvec", "time", "Info"],
            squeeze_me=True,
            struct_as_record=False,
        )
        self._fphvec = np.asarray(light["fphvec"]).ravel()
        self._fampvec = np.asarray(light["fampvec"]).ravel()
        self._time = np.asarray(light["time"]).ravel()
        self._info_struct = light["Info"]
        nch, _, n_time, n_fph, n_famp, ntr = self._pac.shape
        self.nch = nch
        self.dims = (n_time, n_fph, n_famp)
        self.n_trials = ntr

    def slice(self, ch1: int, ch2: int, trial: int) -> np.ndarray:
        return self._pac[ch1, ch2, :, :, :, trial]

    def freq_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        return self._fphvec, self._fampvec

    def time_vector(self) -> np.ndarray:
        return self._time

    def info(self) -> PacInfo:
        info = self._info_struct
        return {
            "method": str(info.method),
            "fres": float(info.fres),
            "twin": float(info.twin),
            "tovp": float(info.tovp),
            "fph": np.asarray(info.fph).ravel(),
            "famp": np.asarray(info.famp).ravel(),
        }

    def close(self) -> None:
        del self._pac


def open_backend(path: Path) -> LegacyPacBackend:
    return LegacyPacBackend(path)


def _channel_remap(ch: int, rat: int, nch: int) -> int:
    """Map output channel index to source channel index.

    Mirrors the fix_channels logic from preprocess.py:
    1. For rats 4, 6, and 7, swap channels 0 and 1 before selection.
    2. Select only channels [0, 2, 3] from the original 4-channel recording.

    After correction, output has 3 channels:
      output 0 -> source 1
      output 1 -> source 2
      output 2 -> source 3
    """
    source = FIXED_CHANNELS[ch]
    if rat in get_configs().RATNUMS_TO_FIX_CHANNELS and nch >= 2 and source == 0:
        return 1
    return source


def _trial_order(
    stim_train: np.ndarray, event_counts: dict[int, int]
) -> list[tuple[int, int]]:
    cursors = {tag: 0 for tag in event_counts}
    order: list[tuple[int, int]] = []
    for tag in stim_train:
        tag = int(tag)
        if tag not in cursors:
            raise ValueError(f"Unknown stimulus tag {tag} in stim train")
        order.append((tag, cursors[tag]))
        cursors[tag] += 1
    if any(cursors[tag] != count for tag, count in event_counts.items()):
        raise ValueError("Stimulus train does not match available trial counts")
    return order


def _build_config(info: PacInfo, nbins: int) -> PacConfig:
    fph = info["fph"]
    famp = info["famp"]
    return PacConfig(
        mode="full",
        nbins=nbins,
        twin=info["twin"],
        tovp=info["tovp"],
        fph=(float(fph[0]), float(fph[-1])),
        famp=(float(famp[0]), float(famp[-1])),
        fres=int(info["fres"]),
        wavelet=info["method"],
        wavelet_method=info["method"],
    )


def _prepare_channel_dir(save_root: Path | str, ch1: int, ch2: int, rat: int) -> Path:
    save_dir = (
        Path(save_root)
        / "full"
        / get_configs().PAC_CHANS_ROUTE((ch1, ch2))
        / f"{get_configs().RATS_SAVEDATA_PREFIX}{rat}"
    )
    if save_dir.exists():
        shutil.rmtree(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def _create_blocks(
    tags: EpochTags, n_blocks: int = N_BLOCKS, ntr_perblock: int = NTR_PERBLOCK
) -> EpochTags:
    expected = n_blocks * ntr_perblock
    if expected != len(tags.etags):
        raise ValueError(
            f"Block count mismatch: expected {expected} etags, got {len(tags.etags)}"
        )

    tags_new = tags.model_copy(deep=True)
    tags_new.blocks = np.repeat(
        np.arange(1, n_blocks + 1, dtype=np.uint16), ntr_perblock
    )
    return tags_new


def _build_full_tags(
    order: list[tuple[int, int]], entstage: int, etimes: np.ndarray
) -> EpochTags:
    n = len(order)
    tags = EpochTags(
        trials=np.arange(n, dtype=np.uint16),
        etags=np.array([tag for tag, _ in order], dtype=np.uint16),
        etimes=etimes.astype(np.float32),
        blocks=np.full(n, entstage, dtype=np.uint16),
    )
    return _create_blocks(tags)


def _stack_chunk(
    accessors: dict[int, LegacyPacBackend],
    order: list[tuple[int, int]],
    ch1: int,
    ch2: int,
    indices: np.ndarray,
) -> np.ndarray:
    dtype = get_configs().DEFAULT_PAC_DTYPE
    slices = []
    for idx in indices:
        tag, trial = order[int(idx)]
        raw = accessors[tag].slice(ch1, ch2, trial)
        slices.append(np.moveaxis(raw, 0, -1))
    return np.array(slices, dtype=dtype)


def _process_subject(
    key: GroupKey,
    event_files: dict[int, Path],
    save_root: Path | str,
    default_nbins: int,
    srate: float,
    n_chunks: int,
    stim_train: np.ndarray,
    event_times: np.ndarray,
    channels_fix: bool,
) -> None:
    """Process PAC data for a single subject."""
    rat, _session, entstage = key
    ratnum = rat - BASE_RATNUM + 1
    accessors = {tag: open_backend(path) for tag, path in event_files.items()}
    try:
        event_counts = {tag: acc.n_trials for tag, acc in accessors.items()}
        order = _trial_order(stim_train, event_counts)

        reference = next(iter(accessors.values()))
        fph_vec, famp_vec = reference.freq_vectors()
        time_vec = reference.time_vector()
        time_vec *= MS_TO_S
        time_vec += reference.info()["twin"] / 2

        config = _build_config(reference.info(), default_nbins)
        etimes = event_times if event_times.size > 0 else np.zeros(len(order))
        full_tags = _build_full_tags(order, entstage, etimes)

        channels = get_configs().CHANNELS_NAME
        if channels_fix:
            channels = np.array(channels)[FIXED_CHANNELS].tolist()

        metadata = SubjectMetadata(ratnum=ratnum, srate=srate, channels=channels)
        chunk_indices = list(np.array_split(np.arange(len(order)), n_chunks))
        chunk_tags = list(_tags_split_generator(full_tags, n_chunks))

        nch = len(FIXED_CHANNELS) if channels_fix else reference.nch

        for ch1 in range(nch):
            for ch2 in range(nch):
                if channels_fix:
                    src_ch1 = _channel_remap(ch1, ratnum, reference.nch)
                    src_ch2 = _channel_remap(ch2, ratnum, reference.nch)
                else:
                    src_ch1 = ch1
                    src_ch2 = ch2

                save_dir = _prepare_channel_dir(save_root, ch1, ch2, ratnum)
                for i, (indices, tags) in enumerate(zip(chunk_indices, chunk_tags)):
                    data = _stack_chunk(accessors, order, src_ch1, src_ch2, indices)
                    chunk = PacModel(
                        data=data,
                        fph=fph_vec,
                        famp=famp_vec,
                        config=config,
                        time=time_vec,
                        tags=tags,
                        metadata=metadata,
                        prp_config=None,
                    )
                    save_pickle(
                        chunk.model_dump(),
                        save_dir / f"{get_configs().PAC_CHUNK_FILE_PREFIX}{i}.pkl",
                    )
                save_json(
                    config.model_dump(),
                    save_dir.parent / get_configs().CONFIG_FILENAME,
                )
    finally:
        for acc in accessors.values():
            acc.close()


def convert_subject_pac(
    mat_dir: Path | str,
    save_root: Path | str,
    stim_trains: dict[GroupKey, np.ndarray],
    event_tags: dict[str, int],
    channels_fix: bool = True,
    srate: float = DEFAULT_SRATE,
    n_chunks: int = 1,
    default_nbins: int = DEFAULT_NBINS,
    event_times: dict[GroupKey, np.ndarray] | None = None,
) -> None:
    event_times = event_times or {}
    groups = discover_groups(mat_dir, event_tags)
    n_chunks = max(1, n_chunks)

    for n, (key, event_files) in enumerate(groups.items()):
        logger.info(f"Loading pac data for rat: {n + 1} / {len(groups)}")
        _process_subject(
            key=key,
            event_files=event_files,
            save_root=save_root,
            default_nbins=default_nbins,
            srate=srate,
            n_chunks=n_chunks,
            stim_train=stim_trains[key],
            event_times=event_times.get(key, np.array([])),
            channels_fix=channels_fix,
        )


def _get_stim_trains(
    data_repo: DataRepository,
    route: str = ".",
    rats_list: list[int] | None = None,
) -> dict[GroupKey, np.ndarray]:
    if rats_list is None:
        rats_list = [8, 9, 10, 11, 12, 13, 14]

    ratnum_min = min(rats_list)
    rats_list_mapped = [r - ratnum_min + 1 for r in rats_list]

    stim_trains: dict[GroupKey, np.ndarray] = {}
    for ri, rmi in zip(rats_list, rats_list_mapped):
        data = data_repo.get_single_data(rmi, route=route)
        group_key: GroupKey = (ri, 1, 0)
        stim_trains[group_key] = data.tags.etags
    return stim_trains


if __name__ == "__main__":
    setup_logging(level=get_configs().LOG_LEVEL)

    event_tags = {"peanut": 20, "lime": 40}
    path = "/mnt/win/Matin/Education/University/Thesis/Lab/Rat data/Results/PAC_Archive/Data/PAC Data (fres16-nbins9-0.5sWin) - ALL TRIALS - Including fph/"

    data_repo = DataRepository(get_configs().PRP_DATA_BASE_PATH)
    stim_trains = _get_stim_trains(data_repo)
    convert_subject_pac(
        mat_dir=path,
        save_root="data/temp",
        stim_trains=stim_trains,
        event_tags=event_tags,
        srate=data_repo.get_single_data(1).metadata.srate,
        n_chunks=get_configs().DEFAULT_N_CHUNKS,
        channels_fix=True,
    )
