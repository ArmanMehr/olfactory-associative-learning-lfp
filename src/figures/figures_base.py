from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from analysis import TemporalDifferenceAnalysisResult
from base import PopulationData, PopulationDynamicData, TrialsFilter
from behavioral import BehavioralData
from configs import get_configs
from features.pac import PacModel
from features.tfd import SpectrogramData
from operations import (
    AverageOverAxis,
    BaselineNormalize,
    BinarizeBehavioralData,
    DataOperation,
    FilterDataByTrials,
    GetDifferenceData,
    LimitDataTime,
    LimitFreq,
    LimitPacFreq,
    TakeInAxis,
    TakeNearestTime,
    remove_bad_epochs_in_population,
)
from preprocess import PreprocessedData
from repository import (
    BehavioralDataRepository,
    DataRepository,
    PacRepository,
    SpectrogramRepository,
)
from utils.file_utils import read_pickle


@dataclass(frozen=True)
class FilterLabel:
    filter: TrialsFilter
    label: str = ""


@dataclass(frozen=True)
class TrialLabels:
    half_labels = ("First half", "Second half")
    half_labels_ac = ("FH", "SH")
    half_tags = ((1, 2, 3, 4), (5, 6, 7, 8))

    appetite_labels = (r"$\mathrm{S+}$", r"$\mathrm{S-}$")
    appetite_tags = (20, 40)

    def get_filters(self, half: int | None = None, appetite: int | None = None):

        if half is not None:
            htags = self.half_tags[half]
            hlab = self.half_labels[half]
        else:
            htags = None
            hlab = ""

        if appetite is not None:
            atags = self.appetite_tags[appetite]
            alab = self.appetite_labels[appetite]
        else:
            atags = None
            alab = ""

        filter = TrialsFilter(blocks=htags, etags=atags)

        if half is not None and appetite is None:
            label = hlab
        elif appetite is not None and half is None:
            label = alab
        else:
            label = f"{alab} in {hlab}"

        return FilterLabel(filter=filter, label=label)


def make_figure(
    grid_dimensions: tuple[int, int],
    fig_grid_coeff: tuple[float, float] = (1, 1),
    height_ratios: Sequence[float] | None = None,
    width_ratios: Sequence[float] | None = None,
) -> tuple[Figure, GridSpec]:
    fig = plt.figure(
        figsize=(
            grid_dimensions[1] * fig_grid_coeff[1],
            grid_dimensions[0] * fig_grid_coeff[0],
        ),
        constrained_layout=True,
    )
    gs = GridSpec(
        grid_dimensions[0],
        grid_dimensions[1],
        figure=fig,
        height_ratios=height_ratios,
        width_ratios=width_ratios,
    )
    return fig, gs


def get_prp_data(base_path: str, route: str) -> PopulationDynamicData[PreprocessedData]:
    repo = DataRepository(base_path)
    return repo.get_all_data(route=route)


def get_preprocessed_beh_data(
    beh_repo: BehavioralDataRepository,
    ratnums: Sequence[int] | None,
    time_limits: tuple[float, float] | None,
    target_beh_tags: Sequence[int],
    remove_badepochs: bool,
    baseline_normalize: bool,
    baseline_tlim: tuple[float, float] | None = None,
    binarize: bool = True,
) -> PopulationDynamicData[BehavioralData]:
    if ratnums is not None:
        beh_data = beh_repo.get_multiple_data(ratnums=ratnums)
    else:
        beh_data = beh_repo.get_all_data()

    beh_data = beh_data.apply_operation(TakeInAxis(indices=[0], axis=1))

    if remove_badepochs:
        remove_bad_epochs_in_population(beh_data, axis=0)

    if time_limits is not None:
        beh_data = beh_data.apply_operation(LimitDataTime(time_limits=time_limits))

    if binarize:
        beh_data = beh_data.apply_operation(
            BinarizeBehavioralData(tags_to_one=target_beh_tags)
        )

    if baseline_normalize:
        beh_data = beh_data.apply_operation(BaselineNormalize(time_lim=baseline_tlim))

    return beh_data


@cache
def get_tf_spectrogram(
    base_path: str, route: str
) -> PopulationDynamicData[SpectrogramData]:
    spec_repo = SpectrogramRepository(base_path)
    return spec_repo.get_all_data(route)


def preprocess_spectrogeam(
    spow: PopulationDynamicData[SpectrogramData],
    channel: int | None,
    tlim: tuple[float, float] | None,
    flim: tuple[float, float] | None,
    baseline_norm: bool,
    average_over_freqs: bool = False,
):
    pipeline: list[DataOperation[SpectrogramData]] = []
    if channel is not None:
        pipeline.append(TakeInAxis(indices=[channel], axis=1))
    if tlim:
        pipeline.append(LimitDataTime(tlim, axis=-1))
    if baseline_norm:
        pipeline.append(BaselineNormalize(axis=-1))
    if flim:
        pipeline.append(LimitFreq(flim, axis=-2))
    if average_over_freqs:
        pipeline.append(AverageOverAxis(axis=-2))
    return spow.apply_operations_pipeline(pipeline)


def filter_average_spectrogram_over_trials(
    spow: PopulationDynamicData[SpectrogramData], trials_filter: TrialsFilter
):
    return spow.apply_operations_pipeline(
        [FilterDataByTrials(trials_filter, axis=0), AverageOverAxis(axis=0)]
    )


def get_pac(base_path: str, route: str) -> PopulationData[PacModel]:
    pac_repo = PacRepository(base_path)
    return pac_repo.get_all_data(route)


def get_pac_dynamic(base_path: str, route: str) -> PopulationDynamicData[PacModel]:
    pac_repo = PacRepository(base_path)
    return pac_repo.get_all_data(route)


def get_pac_como_by_chan_time(
    base_path: str, route: str, chans: tuple[int, int], twin: tuple[float, float]
):
    twin_route = get_configs().PAC_TWIN_ROUTE(twin)
    chans_route = get_configs().PAC_CHANS_ROUTE(chans)
    route = str(Path(route) / "comodulogram" / twin_route / chans_route)
    return get_pac(base_path=base_path, route=route)


def get_pac_full_by_chan_time(
    base_path: str,
    route: str,
    chans: tuple[int, int],
    tpoint: float,
    baseline_norm: bool = False,
    tlim_baseline: tuple[float, float] | None = None,
) -> PopulationDynamicData[PacModel]:
    chans_route = get_configs().PAC_CHANS_ROUTE(chans)
    route = str(Path(route) / "full" / chans_route)
    pac = get_pac_dynamic(base_path=base_path, route=route)

    pipe: list[DataOperation[PacModel]] = []
    if baseline_norm:
        pipe.append(BaselineNormalize(time_lim=tlim_baseline))
    pipe.append(TakeNearestTime(tpoint))

    return pac.apply_operations_pipeline(pipe)


def get_pac_full_by_chans_freqs_intime(
    base_path: str,
    route: str,
    chans: tuple[int, int],
    fph_lim: tuple[float, float] | None = None,
    famp_lim: tuple[float, float] | None = None,
    baseline_norm: bool = False,
    tlim_baseline: tuple[float, float] | None = None,
) -> PopulationDynamicData[PacModel]:
    chans_route = get_configs().PAC_CHANS_ROUTE(chans)
    route = str(Path(route) / "full" / chans_route)
    pac = get_pac_dynamic(base_path=base_path, route=route)

    pipe: list[DataOperation[PacModel]] = []
    if baseline_norm:
        pipe.append(BaselineNormalize(time_lim=tlim_baseline))
    pipe.extend(
        [
            LimitPacFreq(fph=fph_lim, famp=famp_lim, axis_fph=1, axis_famp=2),
            AverageOverAxis(axis=(1, 2)),
        ]
    )

    return pac.apply_operations_pipeline(pipe)


def get_pac_intime_by_chans(
    base_path: str, route: str, chans: tuple[int, int]
) -> PopulationDynamicData[PacModel]:
    chans_route = get_configs().PAC_CHANS_ROUTE(chans)
    route = str(Path(route) / "intime" / chans_route)
    return get_pac_dynamic(base_path=base_path, route=route)


def get_differential_averaged_pac[
    T: (PopulationData[PacModel], PopulationDynamicData[PacModel])
](
    pac: T,
    filters1: TrialsFilter,
    filters2: TrialsFilter,
) -> T:
    pac1 = pac.apply_operations_pipeline(
        [FilterDataByTrials(filters1, axis=0), AverageOverAxis(axis=0)]
    )
    pac2 = pac.apply_operations_pipeline(
        [FilterDataByTrials(filters2, axis=0), AverageOverAxis(axis=0)]
    )

    pac_diff_data: list[PacModel] = []
    for i in range(pac1.n_subjects):
        pac_diff_data.append(GetDifferenceData(data_model_subtr=pac2[i]).apply(pac1[i]))

    return pac.model_copy(deep=True, update={"pop_data": pac_diff_data})


def get_td_results() -> TemporalDifferenceAnalysisResult:
    return TemporalDifferenceAnalysisResult(
        **read_pickle(get_configs().TD_ANALYSIS_SAVE_PATH)
    )
