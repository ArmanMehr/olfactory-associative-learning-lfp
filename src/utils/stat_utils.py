from typing import Literal

import numpy as np
import scipy as sp


def calc_paired_pvalue(
    data: list[np.ndarray],
    stat_test: Literal["ttest", "wilcoxon"] = "ttest",
    alternative: Literal["greater", "less", "two-sided"] = "two-sided",
    axis: int = 0,
) -> float | np.ndarray:
    if stat_test == "wilcoxon":
        pvals = sp.stats.wilcoxon(
            x=data[0], y=data[1], axis=axis, alternative=alternative
        ).pvalue

    pvals = sp.stats.ttest_rel(
        data[0], data[1], axis=axis, alternative=alternative
    ).pvalue

    if np.any(np.isnan(pvals)):
        if isinstance(pvals, np.ndarray):
            pvals = np.nan_to_num(pvals, nan=1)
        else:
            pvals = 1.0

    return pvals


def calc_unpaired_pvalue(
    data: list[np.ndarray],
    stat_test: Literal["ttest", "wilcoxon"] = "ttest",
    alternative: Literal["greater", "less", "two-sided"] = "two-sided",
    axis: int = 0,
) -> float | np.ndarray:

    if stat_test == "wilcoxon":
        return sp.stats.ranksums(
            data[0], data[1], axis=axis, alternative=alternative
        ).pvalue

    return sp.stats.ttest_ind(
        data[0], data[1], axis=axis, alternative=alternative
    ).pvalue


def calc_1samp_pvalue(
    data: np.ndarray,
    popmean: float = 0,
    alternative: Literal["greater", "less", "two-sided"] = "two-sided",
    axis: int = 0,
) -> float | np.ndarray:
    result = sp.stats.ttest_1samp(
        data, popmean=popmean, axis=axis, alternative=alternative
    )
    pvals = result.pvalue

    if isinstance(pvals, (np.floating, np.integer)):
        return float(pvals)
    return pvals


def get_pval_symbol(pval: float, correction_coef: int = 1) -> str:
    if not 0 <= pval <= 1:
        raise ValueError(f"Invalid p-value: {pval}")

    if correction_coef <= 0:
        raise ValueError(f"correction_coef must be positive, got {correction_coef}")

    if pval <= 0.001 / correction_coef:
        return "***"
    if pval <= 0.01 / correction_coef:
        return "**"
    if pval <= 0.05 / correction_coef:
        return "*"
    if pval < 0.1 / correction_coef:
        return "†"
    return "n.s."
