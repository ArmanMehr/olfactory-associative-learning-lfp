from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from base import (
    DataModelBase,
    DynamicDataModelBase,
    PopulationData,
    PopulationDynamicData,
)
from behavioral import BehavioralData
from configs import get_configs
from features.pac import PacModel
from features.tfd import SpectrogramData
from operations import merge_tags
from preprocess import PreprocessedData
from utils.file_utils import read_pickle
from utils.str_utils import find_num_after_str

CONFIGS = get_configs()


class Repository[T: DataModelBase](ABC):
    def __init__(
        self,
        base_path: str | Path,
        data_prefix: str = get_configs().RATS_SAVEDATA_PREFIX,
    ) -> None:
        self.base_path = Path(base_path)
        self.prefix = data_prefix

    @abstractmethod
    def _load_single(self, path: Path) -> T:
        raise NotImplementedError

    # ponytail: repository instances are long-lived; caching keyed on self is intentional
    @lru_cache(maxsize=CONFIGS.REPO_CACHE_SIZE)  # noqa: B019
    def get_single_data(self, ratnum: int, route: str = ".") -> T:
        data_path_list = self._get_data_path_list(route)
        path = data_path_list.get(ratnum)
        if not path:
            raise ValueError(
                f"Data with prefix {self.prefix}{ratnum} doesn't exist in specified path."
            )
        return self._load_single(path)

    def get_multiple_data(
        self, ratnums: Sequence[int], route: str = "."
    ) -> PopulationData[T]:
        return PopulationData(
            pop_data=[self.get_single_data(rn, route) for rn in ratnums]
        )

    def get_all_data(self, route: str = ".") -> PopulationData[T]:
        data_path_list = self._get_data_path_list(route)
        return PopulationData(
            pop_data=[self._load_single(path) for path in data_path_list.values()]
        )

    def data_exists(self, ratnum: int, route: str = ".") -> bool:
        return ratnum in self._get_data_path_list(route)

    # ponytail: repository instances are long-lived; caching keyed on self is intentional
    @cache  # noqa: B019
    def _get_data_path_list(self, route: str) -> dict[int, Path]:
        path = self.base_path / route
        data_files_list: dict[int, Path] = {}
        for child in Path(path).iterdir():
            if self.prefix not in child.name:
                continue
            ratnum = find_num_after_str(child.name, self.prefix)
            data_files_list[ratnum] = child
        return dict(sorted(data_files_list.items()))

    def get_subjects_num(self, route: str = "."):
        return len(self._get_data_path_list(route))


class DynamicRepository[TT: DynamicDataModelBase](Repository[TT]):
    def get_multiple_data(
        self, ratnums: Sequence[int], route: str = "."
    ) -> PopulationDynamicData[TT]:
        return PopulationDynamicData(
            pop_data=[self.get_single_data(rn, route) for rn in ratnums]
        )

    def get_all_data(self, route: str = ".") -> PopulationDynamicData[TT]:
        data_path_list = self._get_data_path_list(route)
        return PopulationDynamicData(
            pop_data=[self._load_single(path) for path in data_path_list.values()]
        )


class DataRepository(DynamicRepository[PreprocessedData]):
    def _load_single(self, path: Path) -> PreprocessedData:
        return PreprocessedData.model_validate(read_pickle(path))


class SpectrogramRepository(DynamicRepository[SpectrogramData]):
    def _load_single(self, path: Path) -> SpectrogramData:
        return SpectrogramData.model_validate(read_pickle(path))


class PacRepository(DynamicRepository[PacModel]):
    def _load_single(self, path: Path) -> PacModel:
        return self._collect_pac_chunks(path)

    def _collect_pac_chunks(self, path: Path) -> PacModel:
        chunk_files: list[Path] = []
        for child in path.iterdir():
            if not child.is_file() or "chunk-" not in child.stem:
                continue
            chunk_files.append(child)
        chunk_files = sorted(chunk_files, key=str)

        first_chunk, *remaining_chunks = chunk_files
        pac = PacModel(**read_pickle(first_chunk))

        for chunk in remaining_chunks:
            pac_chunk = PacModel(**read_pickle(chunk))
            pac.data = np.concatenate([pac.data, pac_chunk.data], axis=0)
            pac.tags = merge_tags(pac.tags, pac_chunk.tags)

        return pac


class BehavioralDataRepository(DynamicRepository[BehavioralData]):
    def _load_single(self, path: Path) -> BehavioralData:
        return BehavioralData.model_validate(read_pickle(path))
