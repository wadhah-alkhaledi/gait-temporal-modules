"""Signal preprocessing.

WhuGAIT and OU-ISIR are used in the pre-segmented form released by Zou et al. (2020) and need
only channel standardization. NJUPT Datasets II and III are continuous recordings: each is
low-pass filtered and cut into windows before standardization (experiments/njupt_window_length.py).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def butterworth_lowpass(x: np.ndarray, fs: float = 50.0, cutoff_hz: float = 20.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter (4th order, 20 Hz cut-off), applied along the last axis."""
    nyquist = fs / 2.0
    if cutoff_hz >= nyquist:
        raise ValueError(f"cutoff_hz={cutoff_hz} must be below the Nyquist frequency ({nyquist} Hz)")
    sos = butter(order, cutoff_hz / nyquist, btype="low", output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def sliding_windows(x: np.ndarray, window: int = 128, overlap: float = 0.5) -> np.ndarray:
    """Cut a (C, T) recording into (N, C, window) windows with stride round(window * (1 - overlap)).
    A trailing remainder shorter than one window is dropped."""
    if x.ndim != 2:
        raise ValueError(f"expected a (C, T) array, got shape {x.shape}")
    channels, length = x.shape
    stride = int(round(window * (1 - overlap)))
    if stride <= 0:
        raise ValueError(f"overlap={overlap} gives a non-positive stride for window={window}")
    n_windows = 1 + (length - window) // stride if length >= window else 0
    out = np.empty((n_windows, channels, window), dtype=x.dtype)
    for i in range(n_windows):
        start = i * stride
        out[i] = x[:, start:start + window]
    return out


class ChannelNormalizer:
    """Per-channel standardization to zero mean and unit variance. Statistics are fitted on the
    development subjects only and applied unchanged to the evaluation subjects."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, windows: np.ndarray) -> "ChannelNormalizer":
        """windows: (N, C, T); statistics are computed per channel over all N * T values."""
        if windows.ndim != 3:
            raise ValueError(f"expected an (N, C, T) array, got shape {windows.shape}")
        self.mean_ = windows.mean(axis=(0, 2), keepdims=True)
        self.std_ = windows.std(axis=(0, 2), keepdims=True)
        if np.any(self.std_ == 0):
            raise ValueError("zero-variance channel in the fitting data")
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("call fit() before transform()")
        return (windows - self.mean_) / self.std_

    def fit_transform(self, windows: np.ndarray) -> np.ndarray:
        return self.fit(windows).transform(windows)
