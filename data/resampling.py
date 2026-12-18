"""Resampling and windowing utilities to align external datasets to the device sampling rate."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

DEVICE_SAMPLING_RATE_HZ: float = 10000.0


def resample_signal(
    signal: np.ndarray,
    src_fs: float,
    dst_fs: float = DEVICE_SAMPLING_RATE_HZ,
) -> np.ndarray:
    """Resample a 1D vibration signal from `src_fs` to `dst_fs` using polyphase filtering."""
    if src_fs <= 0 or dst_fs <= 0:
        raise ValueError("Sampling rates src_fs and dst_fs must be positive.")
    arr = np.asarray(signal, dtype=np.float64).ravel()
    if len(arr) == 0 or np.isclose(src_fs, dst_fs):
        return arr.copy()

    ratio = Fraction(float(dst_fs) / float(src_fs)).limit_denominator(1000)
    resampled = resample_poly(arr, up=ratio.numerator, down=ratio.denominator)
    expected_len = int(round(len(arr) * float(dst_fs) / float(src_fs)))
    if len(resampled) > expected_len:
        resampled = resampled[:expected_len]
    return resampled.astype(np.float64)


def window_signal(
    signal: np.ndarray,
    fs: float = DEVICE_SAMPLING_RATE_HZ,
    window_sec: float = 0.5,
    hop_sec: float = 0.25,
) -> np.ndarray:
    """Slice a 1D signal into overlapping float32 windows of shape (n_windows, win_len)."""
    if window_sec <= 0 or hop_sec <= 0 or fs <= 0:
        raise ValueError("fs, window_sec, and hop_sec must be positive.")
    win_len = int(round(window_sec * fs))
    hop_len = int(round(hop_sec * fs))
    arr = np.asarray(signal, dtype=np.float32).ravel()
    if len(arr) < win_len:
        return np.empty((0, win_len), dtype=np.float32)

    starts = range(0, len(arr) - win_len + 1, hop_len)
    return np.stack([arr[s : s + win_len] for s in starts], axis=0)
