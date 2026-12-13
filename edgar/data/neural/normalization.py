"""Normalization helpers for neural response arrays."""

import numpy as np


def by_vector_norm(response: np.ndarray, axis: int = 0) -> np.ndarray:
    """Normalize responses by their L2 norm along an axis.

    Args:
        response: Response values as a NumPy array.
        axis: Axis along which to compute the norm. Defaults to 0.

    Returns:
        Response values divided by their L2 norm along `axis`. Zero norms are
        not specially handled.
    """
    return response / np.linalg.norm(response, axis=axis, keepdims=True)


def by_peak(response: np.ndarray, peak_values: np.ndarray) -> np.ndarray:
    """Scale each response row by its corresponding peak value.

    Args:
        response: Response array with responses along its first axis.
        peak_values: Peak value for each response in the first axis.

    Returns:
        Response array divided by `peak_values[:, None]`. Zero peak values are
        replaced with `1e-10` before division.
    """
    safe_peaks = np.where(peak_values == 0, 1e-10, peak_values)
    return response / safe_peaks[:, np.newaxis]
