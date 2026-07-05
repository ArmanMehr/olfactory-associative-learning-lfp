from logging import getLogger
from typing import TYPE_CHECKING, Generic, Optional, Self, Sequence, TypeVar

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

if TYPE_CHECKING:
    from operations import DataOperation

logger = getLogger(__name__)


class EpochTags(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    trials: np.ndarray = Field(default_factory=lambda: np.array([], dtype=np.uint16))
    etags: np.ndarray = Field(default_factory=lambda: np.array([], dtype=np.uint16))
    etimes: np.ndarray = Field(default_factory=lambda: np.array([], dtype=np.float32))
    btagtimes: np.ndarray = Field(
        default_factory=lambda: np.array([], dtype=np.float32)
    )
    blocks: np.ndarray = Field(default_factory=lambda: np.array([], dtype=np.uint16))

    @model_validator(mode="after")
    def validate_tags(self) -> Self:
        if self.btagtimes.size == 0 and self.etimes.size > 0:
            self.btagtimes = np.full(
                len(self.etimes), np.nan, dtype=self.etimes.dtype
            )
        if self.trials.ndim != 1:
            raise ValueError("trials must be a 1D vector")
        if self.etags.ndim != 1:
            raise ValueError("etags must be a 1D vector")
        if self.etimes.ndim != 1:
            raise ValueError("etimes must be a 1D vector")
        if self.btagtimes.ndim != 1:
            raise ValueError("btagtimes must be a 1D vector")
        if self.blocks.ndim != 1:
            raise ValueError("blocks must be a 1D vector")
        if not (
            len(self.trials)
            == len(self.etags)
            == len(self.etimes)
            == len(self.btagtimes)
            == len(self.blocks)
        ):
            raise ValueError("Length mismatch")
        return self


class SubjectMetadata(BaseModel):
    ratnum: int | None = None
    srate: float = 0
    channels: Sequence[str] = []
    session_time: float = 0
    nch: int = 0
    nblocks: int = 0


class PreprocessConfig(BaseModel):
    target_rate: float = 2000
    filter_frange: tuple[float, float] = (1, 128)
    filter_order: int = 3
    target_tags: Sequence[int] = (20, 40)
    epoch_timewin: tuple[float, float] = (-2, 8)
    zscore: bool = True
    fix_channels: bool = True
    bad_epochs: Sequence[int] = []


class TrialsFilter(BaseModel):
    blocks: Optional[int | Sequence[int]] = None
    etags: Optional[int | Sequence[int]] = None

    @model_validator(mode="after")
    def _normalize_targets(self) -> Self:
        self.blocks = [self.blocks] if isinstance(self.blocks, int) else self.blocks
        self.etags = [self.etags] if isinstance(self.etags, int) else self.etags
        return self


class DataModelBase(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    data: np.ndarray = Field(default_factory=lambda: np.array([]))
    tags: EpochTags = Field(default_factory=EpochTags)
    metadata: SubjectMetadata
    prp_config: Optional[PreprocessConfig]

    @field_validator("data", mode="before")
    @classmethod
    def _normalize_float_to_array(cls, value):
        if isinstance(value, float):
            return np.atleast_1d(value)
        return value


class DynamicDataModelBase(DataModelBase):
    model_config = {"arbitrary_types_allowed": True}

    time: np.ndarray = Field(default_factory=lambda: np.array([]))


T = TypeVar("T", bound=DataModelBase)
TT = TypeVar("TT", bound=DynamicDataModelBase)


class PopulationData(BaseModel, Generic[T]):
    model_config = {"arbitrary_types_allowed": True}

    pop_data: list[T]

    def apply_operations_pipeline(self, operations: list["DataOperation[T]"]) -> Self:
        new_model = self.model_copy(deep=True)
        for op in operations:
            new_model = new_model.apply_operation(op)
        return new_model

    def apply_operation(self, operation: "DataOperation[T]") -> Self:
        return self.model_copy(
            update={"pop_data": [operation.apply(data) for data in self.pop_data]}
        )

    @property
    def data(self) -> np.ndarray:
        return np.stack(self.get_data_list(), axis=0)

    def get_data_list(self) -> list[np.ndarray]:
        return [d.data for d in self.pop_data]

    @property
    def n_subjects(self) -> int:
        return len(self.pop_data)

    def __len__(self) -> int:
        return len(self.pop_data)

    def __getitem__(self, index: int) -> T:
        return self.pop_data[index]


class PopulationDynamicData(PopulationData[TT], Generic[TT]):
    @property
    def time(self) -> np.ndarray:
        return self.pop_data[0].time
