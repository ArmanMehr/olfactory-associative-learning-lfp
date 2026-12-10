from pathlib import Path

from analysis import (
    CorrelationAnalysis,
    TemporalDifferenceAnalysisResult,
    TemporalDifferenceParamsBound,
    run_td_analysis_for_population,
)
from base import PopulationDynamicData
from behavioral import BehavioralDataPreprocessConfig, preprocess_behavioral_data
from configs import get_configs
from features.pac import PacConfig, process_pac
from features.tfd import SpectrogramConfig, process_spectrogram
from figures.figure_2 import Figure2Config, generate_figure_2
from figures.figure_3 import Figure3Config, generate_figure_3
from figures.figure_4 import Figure4Config, generate_figure_4
from figures.sup_figure_1 import SupFigure1Config, generate_sup_fig_1
from figures.sup_figure_2 import SupFigure2Config, generate_sup_fig_2
from figures.sup_figure_3 import DEFAULT_SUPFIG3_CONFIG, generate_sup_fig_3
from operations import LimitDataTime
from preprocess import (
    PreprocessConfig,
    PreprocessedData,
    preprocess_all_data,
)
from repository import DataRepository, PacRepository
from setup_logging import setup_logging
from utils.file_utils import differentiate_config

default_configs = get_configs()
setup_logging(level=default_configs.LOG_LEVEL)


def run_preprocess(config: PreprocessConfig, route: str) -> None:
    if differentiate_config(default_configs.PRP_DATA_BASE_PATH, config):
        preprocess_all_data(
            main_path=default_configs.RAW_DATA_BASE_PATH,
            destination_path=Path(default_configs.PRP_DATA_BASE_PATH) / route,
            config=config,
        )


def run_behavioral(
    beh_prp_config: BehavioralDataPreprocessConfig,
    prp_repo: DataRepository,
    prp_config: PreprocessConfig,
    route: str,
) -> None:
    if differentiate_config(default_configs.BEH_PRP_DATA_BASE_PATH, prp_config):
        destination_path = str(Path(get_configs().BEH_PRP_DATA_BASE_PATH) / route)
        preprocess_behavioral_data(
            prp_repo=prp_repo,
            config=beh_prp_config,
            prp_route=route,
            destination_path=destination_path,
        )


def run_spectrogram(
    data_repo: DataRepository, config: SpectrogramConfig, route: str
) -> None:
    prp_pop_data = data_repo.get_all_data(route=route)

    destination_path = Path(default_configs.SPC_DATA_BASE_PATH) / route
    if differentiate_config(destination_path, config):
        for subject_data in prp_pop_data.pop_data:
            process_spectrogram(
                subject_data, config=config, destination_path=destination_path
            )


def run_pac_by_chans(
    prp_pop_data: PopulationDynamicData[PreprocessedData],
    config: PacConfig,
    chans: tuple[int, int],
    route: str,
) -> None:
    route_path = Path(route) / default_configs.PAC_CHANS_ROUTE(chans)
    save_path = Path(default_configs.PAC_DATA_BASE_PATH) / config.mode / route_path

    if differentiate_config(save_path, config):
        for subject_data in prp_pop_data.pop_data:
            process_pac(
                prp_data=subject_data,
                chan_phase=chans[0],
                chan_amp=chans[1],
                config=config,
                n_chunks=default_configs.DEFAULT_N_CHUNKS,
                save_path=save_path,
            )


def run_pac_allchans(
    data_repo: DataRepository,
    config: PacConfig,
    route: str,
    ignore_chans: list[tuple[int, int]] | None = None,
) -> None:
    prp_pop_data = data_repo.get_all_data(route=route)
    nch = prp_pop_data[0].metadata.nch

    for ch1 in range(nch):
        for ch2 in range(nch):
            chans = (ch1, ch2)
            if ignore_chans and chans in ignore_chans:
                continue
            run_pac_by_chans(prp_pop_data, config, chans=chans, route=route)


def run_pac_comodulograms(
    data_repo: DataRepository,
    config: PacConfig,
    chans: tuple[int, int],
    twins: list[tuple[float, float]],
    route: str,
):
    prp_pop_data = data_repo.get_all_data(route=route)

    route_path = Path(route)
    for tw in twins:
        conf_temp = config.model_copy(update={"twin": tw})
        route_new = str(route_path / default_configs.PAC_TWIN_ROUTE(tw))
        run_pac_by_chans(
            prp_pop_data=prp_pop_data,
            config=conf_temp,
            chans=chans,
            route=route_new,
        )


def run_pac_full_chans(
    data_repo: DataRepository,
    route: str,
    config: PacConfig,
    chans: tuple[int, int],
    tlim: tuple[float, float],
):
    if config.mode != "full":
        raise ValueError("The PAC config mode must be `full`.")

    prp_pop_data = data_repo.get_all_data(route=route)
    prp_pop_data = prp_pop_data.apply_operation(
        LimitDataTime(time_limits=tlim, axis=-1)
    )
    run_pac_by_chans(
        prp_pop_data=prp_pop_data,
        config=config,
        chans=chans,
        route=route,
    )


def run_pac_full_allchans(
    data_repo: DataRepository,
    route: str,
    config: PacConfig,
    tlim: tuple[float, float],
    selected_chans: list[tuple[int, int]] | None = None,
    ignore_chans: list[tuple[int, int]] | None = None,
):
    for ch1 in range(3):
        for ch2 in range(3):
            chans = (ch1, ch2)
            if ignore_chans and chans in ignore_chans:
                continue
            if selected_chans and chans not in selected_chans:
                continue
            run_pac_full_chans(
                data_repo=data_repo,
                route=route,
                config=config,
                chans=chans,
                tlim=tlim,
            )


def run_td_analysis(
    pac_base_path: str | None,
    route: str,
    chans: tuple[int, int],
    corr_analysis: CorrelationAnalysis,
    params_bounds: TemporalDifferenceParamsBound,
    tlim: tuple[float, float] | None = None,
    baseline_norm: bool = False,
    use_full_pac: bool = True,
    fph_lim: tuple[float, float] | None = None,
    famp_lim: tuple[float, float] | None = None,
) -> TemporalDifferenceAnalysisResult:
    pac_base_path = pac_base_path or default_configs.PAC_DATA_BASE_PATH
    pac_repo = PacRepository(base_path=pac_base_path)

    mode_route = "full" if use_full_pac else "intime"
    route_new = str(Path(route) / mode_route / default_configs.PAC_CHANS_ROUTE(chans))
    pac_pop = pac_repo.get_all_data(route=route_new)
    result = run_td_analysis_for_population(
        pac_pop=pac_pop,
        corr_analysis=corr_analysis,
        params_bounds=params_bounds,
        tlim=tlim,
        baseline_norm=baseline_norm,
        use_full_pac=use_full_pac,
        fph_lim=fph_lim,
        famp_lim=famp_lim,
    )
    return result


if __name__ == "__main__":
    route = "."
    calc_pac = False
    generate_figures = False

    pac_intime_ignore_chans = [(0, 2), (1, 2), (2, 2)]
    pac_como_chans = (1, 1)
    pac_como_twins = [(-0.5, 0), (0, 0.5), (0.5, 1.0), (1.0, 1.5)]

    pac_full_ignore_chans = [(0, 2), (1, 2), (2, 2)]

    td_analysis_chans = (1, 1)
    td_analysis_tlim = (-0.2, 1.5)

    td_analysis_baseline_norm = True
    td_analysis_use_full_pac = True
    td_analysis_pac_path = "data/temp"

    # Preprocessing all raw data
    prp_config = PreprocessConfig(fix_channels=True, epoch_timewin=(-3, 8))
    run_preprocess(config=prp_config, route=route)

    # Get data repository
    data_repo = DataRepository(base_path=default_configs.PRP_DATA_BASE_PATH)

    # Running behavioral data preprocessing
    beh_prp_config = BehavioralDataPreprocessConfig()
    run_behavioral(
        beh_prp_config=beh_prp_config,
        prp_repo=data_repo,
        prp_config=prp_config,
        route=route,
    )

    # Calculating spectrograms
    spow_config = SpectrogramConfig(twin=1, tovp=0.95, flim=(1, 15), nfft=8192)
    run_spectrogram(data_repo=data_repo, config=spow_config, route=route)

    if calc_pac:
        # Calculating pac-comodulograms for channel pairs
        pac_como_config = PacConfig(
            mode="comodulogram",
            twin=(0, 0),
            fph=(2, 15),
            famp=(20, 90),
        )
        run_pac_comodulograms(
            data_repo=data_repo,
            config=pac_como_config,
            chans=pac_como_chans,
            twins=pac_como_twins,
            route=route,
        )

        # Calculating pac-intime for channel pairs intime
        pac_intime_config = PacConfig(
            mode="intime",
            twin=0.5,
            tovp=0.9,
            fph=(3, 5),
            famp=(40, 65),
        )
        run_pac_allchans(
            data_repo=data_repo,
            config=pac_intime_config,
            route=route,
            ignore_chans=pac_intime_ignore_chans,
        )

        # TEMP: FullPAC
        pac_full_config = PacConfig(
            mode="full",
            fph=(2, 15),
            famp=(20, 90),
            twin=0.5,
            tovp=0.9,
        )
        run_pac_full_allchans(
            data_repo=data_repo,
            route=route,
            config=pac_full_config,
            ignore_chans=pac_full_ignore_chans,
            tlim=(-1.5, 8),
        )

    corr_analysis = CorrelationAnalysis(skip_validation=False, skip_permutation=True)
    params_bounds = TemporalDifferenceParamsBound()
    run_td_analysis(
        pac_base_path=td_analysis_pac_path,
        route=route,
        chans=td_analysis_chans,
        corr_analysis=corr_analysis,
        params_bounds=params_bounds,
        tlim=td_analysis_tlim,
        baseline_norm=td_analysis_baseline_norm,
    )

    if generate_figures:
        # Figure 2
        fig2_config = Figure2Config()
        generate_figure_2(fig2_config)

        # Figure 3
        fig3_config = Figure3Config()
        generate_figure_3(fig3_config)

        # Figure 4
        fig4_config = Figure4Config()
        generate_figure_4(fig4_config)

        # Supplementary Figure 1
        supfig1_config = SupFigure1Config()
        generate_sup_fig_1(supfig1_config)

        # Supplementary Figure 2
        supfig2_config = SupFigure2Config()
        generate_sup_fig_2(supfig2_config)

        # Supplementary Figure 3
        supfig3_config = DEFAULT_SUPFIG3_CONFIG
        generate_sup_fig_3(supfig3_config)
