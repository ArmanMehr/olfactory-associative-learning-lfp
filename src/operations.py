from abc import ABC, abstractmethod
from collections.abc import Sequence
from logging import getLogger
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np

from base import (
    DataModelBase,
    DynamicDataModelBase,
    EpochTags,
    PopulationData,
    PopulationDynamicData,
    SubjectMetadata,
    TrialsFilter,
)
from behavioral import BehavioralData
from configs import get_configs
from features.pac import PacModel
from features.psd import PsdData
from features.tfd import SpectrogramData
from preprocess import get_bad_epochs
from utils.calc_utils import moving_average
from utils.slice_utils import average_at_range, limit_array

BADEPOCHS_BASE_PATH = get_configs().BADEPOCHS_BASE_PATH
RATS_SAVEDATA_PREFIX = get_configs().RATS_SAVEDATA_PREFIX

logger = getLogger(__name__)


T = TypeVar("T", bound=DataModelBase)
TT = TypeVar("TT", bound=DynamicDataModelBase)
FreqDataModel = TypeVar("FreqDataModel", SpectrogramData, PsdData)


class DataOperation[T](ABC):
    @abstractmethod
    def apply(self, data_model: T) -> T:
        raise NotImplementedError


def _validate_trial_axis(data_model: DataModelBase, axis: int) -> None:
    if data_model.data.shape[axis] != data_model.tags.etags.shape[0]:
        raise ValueError(
            f"Data model size along axis {axis} is not equal to provided etags size."
        )


def _get_trials_idx(
    trials: Sequence[int], targets: int | Sequence[int]
) -> np.typing.NDArray[np.intp]:
    trials_idx = np.where(np.isin(trials, targets))[0]
    if trials_idx.size > 0:
        return trials_idx
    raise ValueError(f"No trials found for the target(s): {targets}")


def filter_tags(
    tags: EpochTags, trials_idx: np.typing.NDArray[np.intp] | Sequence[int]
) -> EpochTags:
    idx = np.asarray(trials_idx)
    tags_dict = tags.model_dump()
    for key, trials in tags_dict.items():
        tags_dict[key] = trials[idx]
    return EpochTags.model_validate(tags_dict)


def merge_tags(tags: EpochTags, new_tags: EpochTags) -> EpochTags:
    tags_dict = tags.model_dump()
    new_tags_dict = new_tags.model_dump()
    for key in tags_dict:
        tags_dict[key] = np.concatenate((tags_dict[key], new_tags_dict[key]))
    return EpochTags.model_validate(tags_dict)


class FilterDataByTrials(DataOperation[T]):
    def __init__(self, filters: TrialsFilter, axis: int = 0) -> None:
        self.filters = filters
        self.axis = axis

    def apply(self, data_model: T) -> T:
        filters_dict = self.filters.model_dump()

        logger.debug(f"Filtering data by trials: {filters_dict}")
        _validate_trial_axis(data_model, self.axis)

        data_model_new: T = data_model.model_copy(deep=True)
        for key, targets in filters_dict.items():
            trials: Sequence[int] = getattr(data_model_new.tags, key)

            if targets is None or not len(targets) > 0:
                continue

            trials_idx = _get_trials_idx(trials, targets)
            data_model_new.data = np.take(
                data_model_new.data, indices=trials_idx, axis=self.axis
            )
            data_model_new.tags = filter_tags(data_model_new.tags, trials_idx)

        return data_model_new


class LimitDataTime(DataOperation[TT]):
    def __init__(self, time_limits: tuple[float, float] | None, axis: int = -1) -> None:
        self.time_limits = time_limits
        self.axis = axis

    def apply(self, data_model: TT) -> TT:
        logger.debug(f"Limiting data time to {self.time_limits}")
        if self.time_limits is None:
            return data_model
        data_model_new: TT = data_model.model_copy(deep=True)
        data_model_new.data, data_model_new.time = limit_array(
            data_model_new.data,
            data_model_new.time,
            self.time_limits,
            axis=self.axis,
        )
        return data_model_new


class LimitFreq(DataOperation[FreqDataModel]):
    def __init__(
        self, freq_limits: tuple[float, float], axis: int = -2, keepdims: bool = False
    ) -> None:
        self.freq_limits = freq_limits
        self.axis = axis
        self.keepdims = keepdims

    def apply(self, data_model: FreqDataModel) -> FreqDataModel:
        logger.debug(f"Limiting frequency data to {self.freq_limits}")
        self._validate_freq_length(data_model)

        freq_data_new: FreqDataModel = data_model.model_copy(deep=True)
        freq_data_new.data, freq_data_new.freqs = limit_array(
            freq_data_new.data,
            freq_data_new.freqs,
            self.freq_limits,
            axis=self.axis,
        )

        if not self.keepdims:
            freq_data_new.data = freq_data_new.data.squeeze()

        return freq_data_new

    def _validate_freq_length(self, freq_data: FreqDataModel) -> None:
        if freq_data.data.shape[self.axis] != freq_data.freqs.shape[0]:
            raise ValueError(
                "The selected axis in data doesn't have same length "
                "with the frequency vector."
            )


class LimitPacFreq(DataOperation[PacModel]):
    def __init__(
        self,
        fph: tuple[float | None, float | None] | None = None,
        famp: tuple[float | None, float | None] | None = None,
        axis_fph: int = 1,
        axis_famp: int = 2,
        replace: bool = True,
    ) -> None:
        self.fph = fph
        self.famp = famp
        self.replace = replace
        self.axis_fph = axis_fph
        self.axis_famp = axis_famp

    def apply(self, data_model: PacModel) -> PacModel:
        if data_model.config.mode not in ("comodulogram", "full"):
            logger.warning(
                "PAC data has no frequency axis in `intime` mode. Returning pac as it is."
            )
            return data_model
        if not data_model.fph.size > 0 or not data_model.famp.size > 0:
            logger.warning(
                "PAC data doesn't have valid frequency vectors. Returning pac as it is."
            )
            return data_model

        pac_flim = data_model if self.replace else data_model.model_copy(deep=True)
        self._apply_limits(pac_flim, self.fph, "fph", self.axis_fph)
        self._apply_limits(pac_flim, self.famp, "famp", self.axis_famp)
        logger.debug(f"Limited PAC frequencies: fph={self.fph}, famp={self.famp}")
        return pac_flim

    def _apply_limits(
        self,
        pac: PacModel,
        limits: tuple[float | None, float | None] | None,
        freq_attr: str,
        axis: int,
    ) -> None:
        if limits is None:
            return
        freq_arr = getattr(pac, freq_attr)
        low = limits[0] if limits[0] is not None else np.min(freq_arr)
        high = limits[1] if limits[1] is not None else np.max(freq_arr)
        limited_data, limited_freq = limit_array(
            pac.data, freq_arr, (low, high), axis=axis
        )
        pac.data = limited_data
        setattr(pac, freq_attr, limited_freq)


class BaselineNormalize(DataOperation[TT]):
    def __init__(
        self, time_lim: tuple[float, float] | None = None, axis: int = -1
    ) -> None:
        self.time_lim = time_lim
        self.axis = axis

    def apply(self, data_model: TT) -> TT:
        self._validate_baseline_existance(data_model)
        tlim = self._normalize_time_lim(data_model)

        logger.debug(f"Applying baseline normalization with time limits: {tlim}")
        data_model_new = data_model.model_copy(deep=True)
        baseline_avg = average_at_range(
            data_model_new.data,
            data_model_new.time,
            tlim,
            keepdims=True,
            axis=self.axis,
        )
        data_model_new.data -= baseline_avg
        return data_model_new

    def _normalize_time_lim(self, data_model: TT) -> tuple[float, float]:
        if isinstance(self.time_lim, tuple):
            return self.time_lim
        return (data_model.time[0], 0)

    @staticmethod
    def _validate_baseline_existance(data_model: TT) -> None:
        if not np.any(data_model.time < 0):
            raise ValueError("No baseline time exists in data.")


class AverageOverAxis(DataOperation[T]):
    def __init__(
        self,
        axis: int | tuple[int, ...] = -1,
        keepdims: bool = False,
        ignore_nan: bool = False,
    ) -> None:
        self.axis = axis if isinstance(axis, tuple) else (axis,)
        self.keepdims = keepdims
        self.ignore_nan = ignore_nan

    def apply(self, data_model: T) -> T:
        data_model_new = data_model.model_copy(deep=True)

        avg_operator = np.nanmean if self.ignore_nan else np.mean
        mean_data = avg_operator(
            data_model_new.data, axis=self.axis, keepdims=self.keepdims
        )

        data_model_new.data = np.atleast_1d(mean_data)
        return data_model_new


class OrOperationOverAxis(DataOperation[T]):
    def __init__(
        self,
        axis: int | tuple[int, ...] = -1,
        keepdims: bool = False,
        ignore_nan: bool = False,
        numeric_output: bool = True,
    ) -> None:
        self.axis = axis if isinstance(axis, tuple) else (axis,)
        self.keepdims = keepdims
        self.ignore_nan = ignore_nan
        self.numeric_output = numeric_output

    def apply(self, data_model: T) -> T:
        data_model_new = data_model.model_copy(deep=True)
        data_or = self._logical_or(
            data_model_new.data,
            ignore_nan=self.ignore_nan,
            axis=self.axis,
            keepdims=self.keepdims,
        )
        if self.numeric_output:
            data_or = np.astype(data_or, data_model_new.data.dtype)

        data_model_new.data = np.atleast_1d(data_or)
        return data_model_new

    @staticmethod
    def _logical_or(
        a,
        ignore_nan: bool,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
    ) -> np.ndarray:
        a = np.asarray(a)
        if ignore_nan:
            a = np.where(np.isnan(a), False, a)
        return np.logical_or.reduce(a, axis=axis, keepdims=keepdims)


class AndOperationOverAxis(DataOperation[T]):
    def __init__(
        self,
        axis: int | tuple[int, ...] = -1,
        keepdims: bool = False,
        ignore_nan: bool = False,
        numeric_output: bool = True,
    ) -> None:
        self.axis = axis if isinstance(axis, tuple) else (axis,)
        self.keepdims = keepdims
        self.ignore_nan = ignore_nan
        self.numeric_output = numeric_output

    def apply(self, data_model: T) -> T:
        data_model_new = data_model.model_copy(deep=True)
        data_or = self._logical_and(
            data_model_new.data,
            ignore_nan=self.ignore_nan,
            axis=self.axis,
            keepdims=self.keepdims,
        )
        if self.numeric_output:
            data_or = np.astype(data_or, data_model_new.data.dtype)

        data_model_new.data = np.atleast_1d(data_or)
        return data_model_new

    @staticmethod
    def _logical_and(
        a,
        ignore_nan: bool,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
    ) -> np.ndarray:
        a = np.asarray(a)
        if ignore_nan:
            a = np.where(np.isnan(a), False, a)
        return np.logical_and.reduce(a, axis=axis, keepdims=keepdims)


class MaximumOverAxis(DataOperation[T]):
    def __init__(
        self,
        axis: int | tuple[int, ...] = -1,
        keepdims: bool = False,
        ignore_nan: bool = False,
    ) -> None:
        self.axis = axis if isinstance(axis, tuple) else (axis,)
        self.keepdims = keepdims
        self.ignore_nan = ignore_nan

    def apply(self, data_model: T) -> T:
        data_model_new = data_model.model_copy(deep=True)

        max_operator = np.max if self.ignore_nan else np.nanmax
        max_data = max_operator(
            data_model_new.data, axis=self.axis, keepdims=self.keepdims
        )

        data_model_new.data = np.atleast_1d(max_data)
        return data_model_new


class GetDifferenceData(DataOperation[T]):
    def __init__(self, data_model_subtr: T) -> None:
        self.data_model_subtr = data_model_subtr

    def apply(self, data_model: T) -> T:
        data_model_new = data_model.model_copy(deep=True)

        if data_model_new.data.ndim != self.data_model_subtr.data.ndim:
            raise ValueError("Both data models must have same number of dimensions.")

        if data_model_new.data.shape != self.data_model_subtr.data.shape:
            raise ValueError("Both data models must have same shape.")

        try:
            data_model_new.data -= self.data_model_subtr.data
            return data_model_new
        except Exception as e:  # noqa: BLE001 - wrap any subtraction failure as ValueError
            raise ValueError(f"Unable to subtract data: {e}")


class TakeInAxis(DataOperation[T]):
    def __init__(
        self,
        indices: np.ndarray | Sequence[int],
        axis: int = -1,
        keepdims: bool = False,
    ) -> None:
        self.indices = indices
        self.axis = axis
        self.keepdims = keepdims

    def apply(self, data_model: T) -> T:
        logger.debug(f"Taking {self.indices} in axis {self.axis}")
        data_model_new = data_model.model_copy(deep=True)
        data_model_new.data = np.take(
            data_model_new.data, indices=self.indices, axis=self.axis
        )
        if not self.keepdims:
            data_model_new.data = data_model_new.data.squeeze()

        return data_model_new


class TakeTrials(DataOperation[T]):
    def __init__(
        self,
        indices: np.ndarray | Sequence[int],
        axis: int = 0,
        keepdims: bool = False,
    ) -> None:
        self.indices = indices
        self.axis = axis
        self.keepdims = keepdims

    def apply(self, data_model: T) -> T:
        logger.debug(f"Taking {self.indices} in axis {self.axis}")
        data_model_new = data_model.model_copy(deep=True)
        data_model_new.data = np.take(
            data_model_new.data, indices=self.indices, axis=self.axis
        )
        if not self.keepdims:
            data_model_new.data = data_model_new.data.squeeze()

        data_model_new.tags.etags = np.take(
            data_model_new.tags.etags, indices=self.indices, axis=0
        )
        data_model_new.tags.etimes = np.take(
            data_model_new.tags.etimes, indices=self.indices, axis=0
        )
        data_model_new.tags.blocks = np.take(
            data_model_new.tags.blocks, indices=self.indices, axis=0
        )
        data_model_new.tags.btagtimes = np.take(
            data_model_new.tags.btagtimes, indices=self.indices, axis=0
        )

        return data_model_new


class TakeNearestTime(DataOperation[TT]):
    def __init__(self, tpoint: float, axis: int = -1) -> None:
        self.tpoint = tpoint
        self.axis = axis

    def apply(self, data_model: TT) -> TT:
        data_model_new = data_model.model_copy(deep=True)
        idx = self._find_nearest_tidx(time_vec=data_model_new.time)
        data_model_new.data = np.atleast_1d(
            np.take(data_model_new.data, indices=idx, axis=self.axis)
        )
        data_model_new.time = np.atleast_1d(
            np.take(data_model_new.time, indices=idx, axis=0)
        )
        return data_model_new

    def _find_nearest_tidx(self, time_vec: np.ndarray) -> np.intp:
        return np.argmin(np.abs(time_vec - self.tpoint))


class RemoveBadEpochs(DataOperation[T]):
    def __init__(self, bad_epochs: Sequence[int], axis: int = 0) -> None:
        self.bad_epochs = bad_epochs
        self.axis = axis

    def apply(self, data_model: T) -> T:
        if not len(self.bad_epochs) > 0:
            return data_model
        logger.debug("Removing bad epochs...")

        data_model_new = data_model.model_copy(deep=True)
        bad_epochs = [idx - 1 for idx in self.bad_epochs]

        data_model_new.data = np.delete(data_model_new.data, bad_epochs, axis=self.axis)
        data_model_new.tags.trials = np.delete(
            data_model_new.tags.trials, bad_epochs, axis=0
        )
        data_model_new.tags.etags = np.delete(
            data_model_new.tags.etags, bad_epochs, axis=0
        )
        data_model_new.tags.blocks = np.delete(
            data_model_new.tags.blocks, bad_epochs, axis=0
        )
        data_model_new.tags.etimes = np.delete(
            data_model_new.tags.etimes, bad_epochs, axis=0
        )
        data_model_new.tags.btagtimes = np.delete(
            data_model_new.tags.btagtimes, bad_epochs, axis=0
        )
        return data_model_new


class ApplyMovingAverage(DataOperation[T]):
    def __init__(
        self,
        order: int,
        kernel: Literal["filt", "filtfilt"] = "filt",
        valid_range: bool = False,
        axis: int = -1,
    ) -> None:
        self.order: int = order
        self.kernel: Literal["filt", "filtfilt"] = kernel
        self.axis = axis
        self.valid_range = valid_range

    def apply(self, data_model: T) -> T:
        data_model_new = data_model.model_copy(deep=True)
        logger.debug("Applying moving average")
        if self.order <= 1:
            return data_model_new

        data_model_new.data = moving_average(
            data_model_new.data,
            order=self.order,
            kernel=self.kernel,
            axis=self.axis,
        )

        if not self.valid_range:
            return data_model_new

        if self.kernel == "filtfilt":
            idx = np.arange(
                self.order // 2, data_model_new.data.shape[self.axis] - self.order // 2
            )
        else:
            idx = np.arange(self.order, data_model_new.data.shape[self.axis])
        data_model_new.data = np.take(data_model_new.data, indices=idx, axis=self.axis)  # type: ignore

        return data_model_new


class BinarizeBehavioralData(DataOperation[BehavioralData]):
    def __init__(self, tags_to_one: Sequence[int], temp_tag: int = 100) -> None:
        self.tags_to_one = tags_to_one
        self.temp_tag = temp_tag

    def apply(self, data_model: T) -> T:
        logger.debug("Binarizing the behavioral data...")
        beh_data_new = data_model.model_copy(deep=True)

        if self.temp_tag in beh_data_new.data:
            raise ValueError(
                f"The temp_tag: {self.temp_tag} should not be exist in the behavioral data."
            )

        for tag in self.tags_to_one:
            if not np.isin(tag, beh_data_new.data):
                logger.warning(
                    "Tag: %s doesn't exist in rat %s behavioral data.",
                    tag,
                    beh_data_new.metadata.ratnum,
                )
                continue
            beh_data_new.data[beh_data_new.data == tag] = self.temp_tag

        beh_data_new.data[beh_data_new.data != self.temp_tag] = 0
        beh_data_new.data[beh_data_new.data == self.temp_tag] = 1

        return beh_data_new


def remove_bad_epochs_in_population[T: DataModelBase, TT: DynamicDataModelBase](
    pop_data: PopulationData[T] | PopulationDynamicData[TT],
    axis: int = 0,
    bad_epochs_main_path: str | Path = BADEPOCHS_BASE_PATH,
    bad_epochs_dir_prefix: str = RATS_SAVEDATA_PREFIX,
) -> None:
    bad_epochs: dict[int, list[int]] = get_bad_epochs(
        bad_epochs_main_path, bad_epochs_dir_prefix
    )
    pop_data_new: list[T | TT] = []
    for subject_data in pop_data.pop_data:
        if not hasattr(subject_data, "metadata"):
            raise ValueError("Subject data doesn't have metadata attribute.")

        subject_metadata: SubjectMetadata = subject_data.metadata
        if subject_metadata.ratnum is None:
            raise ValueError("Subject metadata doesn't have ratnum.")

        subject_bad_epochs = bad_epochs.get(subject_metadata.ratnum, [])
        if subject_bad_epochs:
            subject_data = RemoveBadEpochs(subject_bad_epochs, axis=axis).apply(
                subject_data
            )
        pop_data_new.append(subject_data)
    pop_data.pop_data = pop_data_new  # type: ignore
