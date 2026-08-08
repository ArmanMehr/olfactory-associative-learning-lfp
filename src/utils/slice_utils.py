from collections.abc import Iterator

import numpy as np


def sliding_windows(
    signal: np.ndarray, sampling_rate: float, twin: float, tovp: float, axis: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows from an input time series along a specified axis.

    Parameters:
        signal (numpy.ndarray): The input time series (can be multidimensional).
        sampling_rate (float): Sampling rate of the signal (Hz).
        twin (float): Length of each window (seconds).
        tovp (float): Overlap between windows (as a fraction, e.g., 0.5 for 50% overlap).
        axis (int): Axis along which to apply sliding windows. Default is 0.

    Returns:
        windows (numpy.ndarray): A 3D array where each slice along the first axis is a windowed segment of the signal.
        window_times (numpy.ndarray): A 1D array of time stamps corresponding to the center of each window.
    """
    if axis < 0:
        axis += signal.ndim

    # Move the specified axis to the front for easier indexing
    signal = np.moveaxis(signal, axis, 0)

    # Total number of samples along the specified axis
    total_samples = signal.shape[0]

    # Number of samples per window
    window_samples = int(twin * sampling_rate)

    # Step size (taking overlap into account)
    step_size = int(window_samples * (1 - tovp))

    # Start and end indices for each window
    start_indices = np.arange(0, total_samples - window_samples + 1, step_size)
    end_indices = start_indices + window_samples

    # Initialize the windows array
    windows = np.array(
        [signal[start:end] for start, end in zip(start_indices, end_indices)]
    )

    # Move the axis back to its original position in the result
    windows = np.moveaxis(windows, 1, axis + 1)

    # windows = [windows[i] for i in range(windows.shape[0])]

    # Compute the time vector for the window centers
    time_vector: np.ndarray = (start_indices + window_samples) / sampling_rate

    return windows, time_vector


def chunk_array(
    array: np.ndarray, chunk_size: int, *, axis: int = 0, drop_last: bool = False
) -> Iterator[np.ndarray]:
    """
    Split a NumPy array into chunks of specified size using a memory-efficient generator.

    Args:
        array: Input NumPy array
        chunk_size: Size of each chunk along the specified axis
        axis: Axis along which to split the array (default: 0)
        drop_last: If True, drop the last chunk if it's smaller than chunk_size

    Yields:
        NumPy array chunks (views where possible to save memory)

    Raises:
        ValueError: If chunk_size <= 0 or axis is invalid
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if axis < 0 or axis >= array.ndim:
        raise ValueError(f"Invalid axis {axis} for array with {array.ndim} dimensions")

    total_size = array.shape[axis]

    for start in range(0, total_size, chunk_size):
        end = min(start + chunk_size, total_size)

        # Create slice object for the specified axis
        slices = [slice(None)] * array.ndim
        slices[axis] = slice(start, end)

        chunk = array[tuple(slices)]

        # Optionally drop incomplete last chunk
        if drop_last and chunk.shape[axis] < chunk_size:
            break

        yield chunk


def get_range_idx(arr: np.ndarray, rng: tuple[float, float]) -> np.ndarray:
    tlim = (np.min(rng), np.max(rng))
    return np.logical_and(arr >= tlim[0], arr <= tlim[1])


def limit_array(
    arr: np.ndarray,
    arr_tolimit: np.ndarray,
    limits: tuple[float, float],
    axis: int = -1,
    keepdims: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    idx = get_range_idx(arr_tolimit, limits)

    if np.all(idx):
        return arr, arr_tolimit

    if not np.any(idx):
        raise ValueError("The limits window doesn't exist in the array.")

    idx = np.where(idx)[0]
    new_arr = np.take(arr, indices=idx, axis=axis)
    new_arr_tolimit = arr_tolimit[idx]

    if not keepdims:
        new_arr_tolimit = new_arr_tolimit.squeeze()

    return new_arr, new_arr_tolimit


def maximum_at_range(
    arr: np.ndarray,
    range_arr: np.ndarray,
    time_range: tuple[float, float],
    axis: int = -1,
) -> np.ndarray:
    idx = get_range_idx(range_arr, time_range)

    if not np.any(idx):
        raise ValueError("Range is not valid.")

    idx = np.where(idx)[0]
    return np.take(arr, indices=idx, axis=axis).max(axis=axis)


def average_at_range(
    arr: np.ndarray,
    range_arr: np.ndarray,
    time_range: tuple[float, float],
    keepdims: bool = False,
    axis: int = -1,
) -> np.ndarray:
    idx = get_range_idx(range_arr, time_range)

    if not np.any(idx):
        raise ValueError("Range is not valid.")

    idx = np.where(idx)[0]
    mean_data = np.take(arr, indices=idx, axis=axis).mean(axis=axis, keepdims=keepdims)
    return np.atleast_1d(mean_data)


def calc_mean_sem(
    data: np.ndarray, ignore_nan: bool = False, axis: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    mean_func = np.nanmean if ignore_nan else np.mean
    std_func = np.nanstd if ignore_nan else np.std

    mean = mean_func(data, axis=axis)
    sample_count = (
        np.sum(np.logical_not(np.isnan(data)), axis=axis)
        if ignore_nan
        else data.shape[axis]
    )
    sem = std_func(data, axis=axis) / np.sqrt(sample_count)

    return mean, sem
