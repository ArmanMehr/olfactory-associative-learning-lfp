from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy as sp
from numpy.lib.array_utils import normalize_axis_index


def nan_lfilter(
    data: npt.ArrayLike,
    b: npt.ArrayLike,
    a: npt.ArrayLike,
    kernel: Literal["filt", "filtfilt"] = "filtfilt",
    axis: int = 0,
) -> npt.NDArray[np.float64]:
    data_arr = np.asarray(data)
    filtered_output = np.full_like(data_arr, np.nan, dtype=np.float64)

    axis_idx = normalize_axis_index(axis, data_arr.ndim)

    filter_map = {
        "filt": sp.signal.lfilter,
        "filtfilt": sp.signal.filtfilt,
    }

    kernel_lower = kernel.lower()
    if kernel_lower not in filter_map:
        raise ValueError(
            f"Unknown filter kernel '{kernel}'. "
            f"Valid options are: {list(filter_map.keys())}"
        )

    filter_func = filter_map[kernel_lower]

    for idx in np.ndindex(*[s for i, s in enumerate(data_arr.shape) if i != axis_idx]):
        full_idx = list(idx[:axis_idx]) + [slice(None)] + list(idx[axis_idx:])
        full_idx_tuple = tuple(full_idx)

        segment = data_arr[full_idx_tuple]
        mask = ~np.isnan(segment)

        if np.any(mask):
            filtered_vals = filter_func(np.asarray(b), np.asarray(a), segment[mask])
            filtered_output[full_idx_tuple][mask] = filtered_vals

    return filtered_output


def moving_average(
    sig: npt.ArrayLike,
    order: int,
    kernel: Literal["filt", "filtfilt"] = "filtfilt",
    axis: int = 0,
) -> npt.NDArray[np.float64]:
    num = np.ones(order) / order
    return nan_lfilter(sig, num, 1, kernel=kernel, axis=axis)
