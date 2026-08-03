from abc import ABC, abstractmethod
from functools import partial
from logging import getLogger
from pathlib import Path
from typing import Any, Generic, Literal, Optional, Sequence, TypeVar, cast

import numpy as np
from pydantic import BaseModel, Field, field_validator
from scipy.optimize import Bounds, differential_evolution
from scipy.stats import PermutationMethod, pearsonr

from base import PopulationData, PopulationDynamicData, TrialsFilter
from configs import get_configs
from features.pac import PacModel
from operations import (
    AverageOverAxis,
    BaselineNormalize,
    DataOperation,
    FilterDataByTrials,
    LimitDataTime,
    LimitPacFreq,
    MaximumOverAxis,
)
from utils.file_utils import differentiate_config, read_pickle, save_json, save_pickle
from utils.stat_utils import calc_1samp_pvalue, calc_paired_pvalue, calc_unpaired_pvalue

logger = getLogger(__name__)


WindowOperation = Literal["avg", "max"]
StatTest = Literal["ttest", "wilcoxon"]
Alternative = Literal["greater", "less", "two-sided"]


class AnalysisResult(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    result_data: np.ndarray
    pvalues: np.ndarray | float

    def to_plotter_data(self) -> list[np.ndarray]:
        return [np.asarray(data).squeeze() for data in np.atleast_1d(self.result_data)]


class TemporalDifferenceParamsBound(BaseModel):
    epsilon: tuple[float, float] = (0.2, 0.7)
    discount_factor: tuple[float, float] = (1.0, 1.0)
    trace_decay: tuple[float, float] = (0.0, 0.75)
    tstart_win: tuple[float, float] = (0.7, 1.4)
    tend_win: tuple[float, float] = (0.8, 1.4)


class TemporalDifferenceFit(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    epsilon: float
    discount_factor: float
    trace_decay: float
    reward_window: tuple[float, float]


class TemporalDifferenceSubjectResult(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    delta: np.ndarray
    delta_flatten: np.ndarray
    pac_data: np.ndarray
    corr_coef: np.ndarray
    pvalue: np.ndarray | float
    fit: TemporalDifferenceFit
    time: np.ndarray


def my_pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    numerator = np.sum(x_centered * y_centered)
    denominator = np.sqrt(
        np.sum(x_centered * x_centered) * np.sum(y_centered * y_centered)
    )
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


T = TypeVar("T")


class Analysis(BaseModel, ABC, Generic[T]):
    model_config = {"arbitrary_types_allowed": True}

    alternative: Alternative = "two-sided"

    @abstractmethod
    def run(self, pop_data: T) -> AnalysisResult:
        raise NotImplementedError


class TrialsBasedAnalysis(Analysis[T], ABC):
    comparisons: list[TrialsFilter]
    stat_test: StatTest = "ttest"
    ignore_nan: bool = False

    @field_validator("comparisons")
    @classmethod
    def validate_two_comparisons(cls, value: list[TrialsFilter]) -> list[TrialsFilter]:
        if len(value) != 2:
            raise ValueError(
                f"comparisons must contain exactly two elements, got {len(value)}"
            )
        return value

    def _comparison_result(self, pop_data: PopulationData) -> AnalysisResult:
        comparison_data = self._extract_comparison_data(pop_data)
        return AnalysisResult(
            result_data=np.stack(comparison_data, axis=0),
            pvalues=self._calculate_paired_pvalues(comparison_data),
        )

    def _extract_comparison_data(self, pop_data: PopulationData) -> list[np.ndarray]:
        return [
            self._extract_single_comparison(pop_data, comparison)
            for comparison in self.comparisons
        ]

    def _extract_single_comparison(
        self, pop_data: PopulationData, comparison: TrialsFilter
    ) -> np.ndarray:
        pipeline: list[DataOperation] = [
            FilterDataByTrials(comparison),
            AverageOverAxis(axis=0),
        ]
        filtered_data = pop_data.apply_operations_pipeline(pipeline)
        return filtered_data.data.squeeze()

    def _calculate_paired_pvalues(
        self, comparison_data: list[np.ndarray]
    ) -> np.ndarray | float:
        return calc_paired_pvalue(
            comparison_data,
            stat_test=self.stat_test,
            alternative=self.alternative,
            axis=0,
        )

    def _get_reducer(self, axis: int | tuple[int, ...], operation: WindowOperation):
        if operation == "avg":
            return AverageOverAxis(axis=axis, ignore_nan=self.ignore_nan)
        return MaximumOverAxis(axis=axis, ignore_nan=self.ignore_nan)


class SimpleAnalysis(Analysis[PopulationData]):
    pop_data_comp: PopulationData
    stat_test: StatTest = "ttest"
    paired: bool = True

    def run(self, pop_data: PopulationData) -> AnalysisResult:
        data = pop_data.data
        data_comp = self.pop_data_comp.data

        if data.ndim != 2 or data_comp.ndim != 2:
            raise ValueError(
                "Both population data and comparing population data must be 2D arrays"
            )

        comparison_data = [data, data_comp]
        if self.paired:
            stat_test = calc_paired_pvalue
        else:
            stat_test = calc_unpaired_pvalue

        pvalues = stat_test(
            comparison_data,
            stat_test=self.stat_test,
            alternative=self.alternative,
            axis=0,
        )

        return AnalysisResult(
            result_data=np.stack(comparison_data, axis=0), pvalues=pvalues
        )


class SimpleAnalysisOneSample(Analysis[PopulationData]):
    popmean: float = 0

    def run(self, pop_data: PopulationData) -> AnalysisResult:
        data = pop_data.data.squeeze()
        if data.ndim not in (1, 2):
            raise ValueError("Population data must be a 1D or 2D array")
        pvalues = calc_1samp_pvalue(
            data, popmean=self.popmean, alternative=self.alternative, axis=0
        )
        return AnalysisResult(result_data=data, pvalues=pvalues)


class IntimeAnalysis(TrialsBasedAnalysis[PopulationDynamicData]):
    time_window: tuple[float, float]
    window_op: WindowOperation = "max"

    def run(self, pop_data: PopulationDynamicData) -> AnalysisResult:
        windowed_data = self._reduce_time_window(pop_data)
        return self._comparison_result(windowed_data)

    def _reduce_time_window(
        self, pop_data: PopulationDynamicData
    ) -> PopulationDynamicData:
        pipeline: list[DataOperation] = [
            LimitDataTime(self.time_window, axis=-1),
            self._get_reducer(axis=-1, operation=self.window_op),
        ]
        return pop_data.apply_operations_pipeline(pipeline)


class MeshAnalysis(TrialsBasedAnalysis[PopulationData]):
    xwindow: tuple[float, float]
    ywindow: tuple[float, float]
    xaxis: int = -1
    yaxis: int = -1
    window_op: WindowOperation = "max"
    ignore_nan: bool = False

    def run(self, pop_data: PopulationData) -> AnalysisResult:
        windowed_data = self._reduce_mesh_window(pop_data)
        return self._comparison_result(windowed_data)

    def _reduce_mesh_window(self, pop_data: PopulationData) -> PopulationData:
        pipeline: list[DataOperation] = [
            LimitDataTime(self.xwindow, axis=self.xaxis),
            LimitDataTime(self.ywindow, axis=self.yaxis),
            self._get_reducer(axis=(self.xaxis, self.yaxis), operation=self.window_op),
        ]
        return pop_data.apply_operations_pipeline(pipeline)


class CorrelationAnalysis(BaseModel):
    n_perm: int = 1000
    alternative: Alternative = "two-sided"
    skip_validation: bool = False
    skip_permutation: bool = False

    def run(self, data: list[np.ndarray]) -> AnalysisResult:
        x_data, y_data = self._prepare_data(data)
        if self.skip_permutation:
            correlation = my_pearsonr(x_data, y_data)
            return AnalysisResult(
                result_data=np.atleast_1d(correlation),
                pvalues=np.array([]),
            )
        correlation, pvalue = self._permutation_correlation(x_data, y_data)
        return AnalysisResult(result_data=np.atleast_1d(correlation), pvalues=pvalue)

    def _prepare_data(self, data: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        x_data, y_data = data[0], data[1]
        if self.skip_validation:
            return x_data, y_data
        self._validate_input_list(data)
        self._validate_arrays(x_data, y_data)
        return self._remove_nonfinite_pairs(x_data, y_data)

    def _validate_input_list(self, data: list[np.ndarray]) -> None:
        if len(data) != 2:
            raise ValueError("data must contain exactly two arrays")

    def _validate_arrays(self, x_data: np.ndarray, y_data: np.ndarray) -> None:
        if not isinstance(x_data, np.ndarray) or not isinstance(y_data, np.ndarray):
            raise TypeError("Both elements must be numpy arrays")
        if x_data.ndim != 1 or y_data.ndim != 1:
            raise ValueError("Arrays must be 1-dimensional")
        if len(x_data) != len(y_data):
            raise ValueError("Arrays must have the same length")

    def _remove_nonfinite_pairs(
        self, x_data: np.ndarray, y_data: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        finite_mask = np.isfinite(x_data) & np.isfinite(y_data)
        x_clean = x_data[finite_mask]
        y_clean = y_data[finite_mask]
        if len(x_clean) < 2:
            raise ValueError("At least two finite points required for correlation")
        return x_clean, y_clean

    def _permutation_correlation(
        self, x_data: np.ndarray, y_data: np.ndarray
    ) -> tuple[float, float]:
        permutation_method = PermutationMethod(n_resamples=self.n_perm)
        result = pearsonr(
            x_data,
            y_data,
            method=permutation_method,
            alternative=self.alternative,
        )
        return float(result.statistic), float(result.pvalue)


class TemporalDifferenceAnalysisResult(AnalysisResult):
    model_config = {"arbitrary_types_allowed": True}

    delta: np.ndarray = Field(default_factory=lambda: np.array([]))
    pac_data: np.ndarray = Field(default_factory=lambda: np.array([]))
    corr_coef: np.ndarray = Field(default_factory=lambda: np.array([]))
    fits: list[TemporalDifferenceFit] = Field(default_factory=list)
    time: np.ndarray = Field(default_factory=lambda: np.array([]))


class TemporalDifferenceAnalysis(Analysis[PopulationDynamicData[PacModel]]):
    params_bounds: TemporalDifferenceParamsBound
    corr_analysis: CorrelationAnalysis
    rewarded_tag: int = 20
    tolerance: float = 1e-3
    n_workers: int = -1

    def run(
        self, pop_data: PopulationDynamicData[PacModel]
    ) -> TemporalDifferenceAnalysisResult:
        subject_results = [
            self._run_subject(pop_data[index]) for index in range(len(pop_data))
        ]
        return self._build_result(subject_results)

    def _run_subject(self, pac_model: PacModel) -> TemporalDifferenceSubjectResult:
        logger.info(
            f"Fitting TD parameters into PAC data for Rat-{pac_model.metadata.ratnum}"
        )
        stimulus_sequence = self._get_reward_sequence(pac_model)
        sampling_rate = self._get_sampling_rate(pac_model.time)
        fit = self._fit_subject(
            pac_model.data, stimulus_sequence, pac_model.time, sampling_rate
        )
        delta, delta_flatten, pac_data = self._get_subject_delta_and_pac(
            pac_model.data,
            stimulus_sequence,
            pac_model.time,
            sampling_rate,
            fit,
        )

        self.corr_analysis.skip_permutation = False
        self.corr_analysis.skip_validation = False
        correlation_result = self.corr_analysis.run([delta_flatten, pac_data])
        self.corr_analysis.skip_permutation = True
        self.corr_analysis.skip_validation = True

        self._log_subject_fit(pac_model, fit, correlation_result)
        return TemporalDifferenceSubjectResult(
            delta=delta,
            delta_flatten=delta_flatten,
            pac_data=pac_data,
            corr_coef=correlation_result.result_data,
            pvalue=correlation_result.pvalues,
            fit=fit,
            time=pac_model.time,
        )

    def _get_reward_sequence(self, pac_model: PacModel) -> np.ndarray:
        return (pac_model.tags.etags == self.rewarded_tag).astype(int)

    def _get_sampling_rate(self, time: np.ndarray) -> float:
        if len(time) < 2:
            raise ValueError("time must contain at least two samples")
        return float(1 / (time[1] - time[0]))

    def _fit_subject(
        self,
        pac_data: np.ndarray,
        stimulus_sequence: np.ndarray,
        time: np.ndarray,
        sampling_rate: float,
    ) -> TemporalDifferenceFit:
        objective = partial(
            self.objective,
            pac_data=pac_data,
            stim_sequence=stimulus_sequence,
            time_pac=time,
            fs_pac=sampling_rate,
        )
        optimization_result = differential_evolution(
            objective,
            self._get_bounds(),
            tol=self.tolerance,
            polish=True,
            workers=self.n_workers,
            updating="deferred",
        )
        epsilon, discount_factor, trace_decay, reward_start, reward_end = (
            optimization_result.x
        )
        return TemporalDifferenceFit(
            epsilon=float(epsilon),
            discount_factor=float(discount_factor),
            trace_decay=float(trace_decay),
            reward_window=(float(reward_start), float(reward_end)),
        )

    def _get_subject_delta_and_pac(
        self,
        pac_data: np.ndarray,
        stimulus_sequence: np.ndarray,
        time: np.ndarray,
        sampling_rate: float,
        fit: TemporalDifferenceFit,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, td_errors, _, _ = self.delta_rule(
            reward_window=fit.reward_window,
            stimulus_sequence=stimulus_sequence,
            time_bounds=(float(time[0]), float(time[-1])),
            epsilon=fit.epsilon,
            sampling_rate=sampling_rate,
            trace_decay=fit.trace_decay,
            discount_factor=fit.discount_factor,
        )
        delta_flatten, pac_flatten = self._flatten_rewarded_nonzero(
            td_errors, pac_data, stimulus_sequence
        )
        return td_errors, delta_flatten, pac_flatten

    def _flatten_rewarded_nonzero(
        self,
        td_errors: np.ndarray,
        pac_data: np.ndarray,
        stimulus_sequence: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        rewarded_trials = stimulus_sequence == 1
        rewarded_delta = td_errors[rewarded_trials]
        rewarded_pac = pac_data[rewarded_trials]
        n_time_bins = min(rewarded_delta.shape[-1], rewarded_pac.shape[-1])
        rewarded_delta = rewarded_delta[..., :n_time_bins]
        rewarded_pac = rewarded_pac[..., :n_time_bins]
        nonzero_mask = rewarded_delta != 0
        return (
            rewarded_delta[nonzero_mask].flatten(),
            rewarded_pac[nonzero_mask].flatten(),
        )

    def _build_result(
        self, subject_results: list[TemporalDifferenceSubjectResult]
    ) -> TemporalDifferenceAnalysisResult:
        return TemporalDifferenceAnalysisResult(
            result_data=np.array([subject.delta for subject in subject_results]),
            delta=np.array(
                [subject.delta_flatten for subject in subject_results], dtype=object
            ),
            pac_data=np.array(
                [subject.pac_data for subject in subject_results], dtype=object
            ),
            corr_coef=np.array([subject.corr_coef for subject in subject_results]),
            pvalues=np.array([subject.pvalue for subject in subject_results]),
            fits=[subject.fit for subject in subject_results],
            time=subject_results[0].time,
        )

    def _log_subject_fit(
        self,
        pac_model: PacModel,
        fit: TemporalDifferenceFit,
        correlation_result: AnalysisResult,
    ) -> None:
        rat_number = pac_model.metadata.ratnum
        rat_number = rat_number if rat_number else "N/A"
        logger.info(
            "TD-PAC Fitting: Rat %s -> eps: %s, gam: %s, lam: %s, "
            "time_reward: %s, objective: %s, pval: %s",
            rat_number,
            fit.epsilon,
            fit.discount_factor,
            fit.trace_decay,
            list(fit.reward_window),
            correlation_result.result_data,
            correlation_result.pvalues,
        )

    def _get_bounds(self) -> Bounds:
        bounds = list(self.params_bounds.model_dump().values())
        lower_bounds = np.asarray([bound[0] for bound in bounds], dtype=np.float64)
        upper_bounds = np.asarray([bound[1] for bound in bounds], dtype=np.float64)
        return cast(
            Bounds[tuple[Any, ...], np.float64], Bounds(lower_bounds, upper_bounds)
        )

    @staticmethod
    def delta_rule(
        stimulus_sequence: np.ndarray | Sequence[int | float],
        reward_window: tuple[float, float] = (1.0, 1.2),
        time_bounds: tuple[float, float] = (0.0, 4.0),
        epsilon: float = 0.4,
        sampling_rate: float = 20.0,
        trace_decay: float = 0.0,
        discount_factor: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        time_arr = np.arange(time_bounds[0], time_bounds[1], 1.0 / sampling_rate)
        stimulus = np.asarray(stimulus_sequence, dtype=int)
        n_trials = len(stimulus)
        trials = np.arange(n_trials)
        n_time_bins = len(time_arr)

        reward_mask_bool = (time_arr >= reward_window[0]) & (
            time_arr <= reward_window[1]
        )

        value_function = np.zeros((n_trials, n_time_bins))
        td_errors = np.zeros((n_trials, n_time_bins))

        eligibility_trace_cue = np.zeros(n_time_bins)
        decay_factor = discount_factor * trace_decay

        for trial in range(n_trials):
            reward = stimulus[trial]
            cue = stimulus[trial]
            eligibility_trace_cue[:] = 0.0

            has_reward = reward > 0

            for time_index in range(n_time_bins):
                reward_value = (
                    1.0 if (has_reward and reward_mask_bool[time_index]) else 0.0
                )

                if time_index < n_time_bins - 1:
                    next_value = value_function[cue, time_index + 1]
                else:
                    next_value = 0.0

                delta = (
                    reward_value
                    + discount_factor * next_value
                    - value_function[cue, time_index]
                )
                td_errors[trial, time_index] = delta

                eligibility_trace_cue[time_index] += 1.0

                value_function[cue, : time_index + 1] += (
                    epsilon * delta * eligibility_trace_cue[: time_index + 1]
                )
                eligibility_trace_cue[: time_index + 1] *= decay_factor

        return value_function, td_errors, time_arr, trials

    def objective(
        self,
        params: np.ndarray,
        pac_data: np.ndarray,
        stim_sequence: np.ndarray | Sequence[int],
        time_pac: np.ndarray,
        fs_pac: float,
    ) -> float:
        epsilon, discount_factor, trace_decay, reward_start, reward_end = params
        if (reward_end - reward_start) < (1 / fs_pac):
            return 1.0

        stimulus_sequence = np.asarray(stim_sequence, dtype=int)
        _, td_errors, _, _ = self.delta_rule(
            stimulus_sequence=stimulus_sequence,
            epsilon=epsilon,
            discount_factor=discount_factor,
            time_bounds=(float(time_pac[0]), float(time_pac[-1])),
            reward_window=(reward_start, reward_end),
            trace_decay=trace_decay,
            sampling_rate=fs_pac,
        )
        delta_data, pac_rewarded = self._flatten_rewarded_nonzero(
            td_errors, pac_data, stimulus_sequence
        )
        if len(delta_data) < 2:
            return 1.0
        return -my_pearsonr(delta_data, pac_rewarded)


def run_td_analysis_for_population(
    pac_pop: PopulationDynamicData[PacModel],
    corr_analysis: CorrelationAnalysis,
    params_bounds: TemporalDifferenceParamsBound,
    tlim: Optional[tuple[float, float]] = None,
    baseline_norm: bool = False,
    use_full_pac: bool = True,
    fph_lim: Optional[tuple[float, float]] = None,
    famp_lim: Optional[tuple[float, float]] = None,
) -> TemporalDifferenceAnalysisResult:
    save_path = get_configs().TD_ANALYSIS_SAVE_PATH
    config = {
        "corr_conf": corr_analysis.model_dump(),
        "params": params_bounds.model_dump(),
        "tlim": tlim,
        "baseline_norm": baseline_norm,
    }

    config_path = Path(save_path).parent / "config.json"
    if differentiate_config(config_path.parent, config):
        pipe: list[DataOperation] = []
        if use_full_pac:
            pipe.append(LimitPacFreq(fph=fph_lim, famp=famp_lim))
            pipe.append(AverageOverAxis(axis=(1, 2)))
        if tlim:
            pipe.append(LimitDataTime(time_limits=tlim, axis=-1))
        if baseline_norm:
            pipe.append(BaselineNormalize(axis=-1))
        pac_pop = pac_pop.apply_operations_pipeline(pipe)

        result = TemporalDifferenceAnalysis(
            params_bounds=params_bounds, corr_analysis=corr_analysis
        ).run(pop_data=pac_pop)

        if save_path:
            save_pickle(result.model_dump(), save_path)
            save_json(config, config_path)
    else:
        result = TemporalDifferenceAnalysisResult(**read_pickle(save_path))
    return result
