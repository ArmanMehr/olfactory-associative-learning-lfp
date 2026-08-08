from collections.abc import Callable, Sequence
from functools import cache
from typing import Literal

from numpy import float16
from pydantic import SkipValidation
from pydantic_settings import BaseSettings

LoggingLevels = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Configs(BaseSettings):
    model_config = {"arbitrary_types_allowed": True}

    # Log level at run
    LOG_LEVEL: LoggingLevels = "INFO"

    # Configs filename
    CONFIG_FILENAME: str = "config.json"

    # Base paths
    RAW_DATA_BASE_PATH: str = "data/raw"
    BEH_RAW_DATA_BASE_PATH: str = "data/behavioral/raw"
    BEH_PRP_DATA_BASE_PATH: str = "data/behavioral/preprocessed"
    PRP_DATA_BASE_PATH: str = "data/preprocessed"
    PAC_DATA_BASE_PATH: str = "data/pac"
    SPC_DATA_BASE_PATH: str = "data/spectrogram"
    BADEPOCHS_BASE_PATH: str = "data/bad-epochs"

    # Routes
    REMOVED_BADEPOCHS_ROUTE: str = "removed-bad-epochs"

    # Behavioral data
    BEHAVIORAL_LABELLER_PREFIX: str = "p"

    # Reading raw data
    INFO_FILE_NAME: str = "Info.txt"
    DATA_FILE_NAME: str = "Data"

    # Preprocessing
    CHANNELS_NAME: Sequence[str] = ["HC", "LP-HC", "dSTR", "mPFC"]
    RATNUMS_TO_FIX_CHANNELS: Sequence[int] = (4, 6, 7)
    BLOCK_INIT_TAG: int = 255
    ITI_TAG: int = 10
    RATS_SAVEDATA_PREFIX: str = "rat_"

    # PAC calculation
    DEFAULT_PAC_DTYPE: SkipValidation[type] = float16
    PAC_CHUNK_FILE_PREFIX: str = "chunk-"
    DEFAULT_N_CHUNKS: int = 8
    PAC_TWIN_ROUTE: Callable[[tuple[float, float]], str] = lambda twin: (
        f"{twin[0]:g}s-{twin[1]:g}s"
    )
    PAC_CHANS_ROUTE: Callable[[tuple[int, int]], str] = lambda chans: (
        f"ch{chans[0]}-ch{chans[1]}"
    )

    # Repository
    REPO_CACHE_SIZE: int = 8

    # Plots
    FIGURES_BASE_PATH: str = "figures/"
    COLORMAP: str = "coolwarm"
    INTIME_COMP_COLORS_1: list[str] = ["darkblue", "royalblue"]
    INTIME_COMP_COLORS_2: list[str] = ["darkslateblue", "mediumslateblue"]
    STIM_ONSET_COLOR: str = "gray"
    STIM_ONSET_LW: float = 3
    DASHEDLINE_COLOR: str = "gray"
    DASHEDLINE_LW: float = 3
    HIGHLIGHT_COLOR: str = "k"
    HIGHLIGHT_ALPHA: float = 0.1

    # TD Analysis
    TD_ANALYSIS_SAVE_PATH: str = "data/td-analysis/td_analysis.pkl"


@cache
def get_configs() -> Configs:
    return Configs()
