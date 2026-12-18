"""Vibration feature extractor (RMS, kurtosis, crest factor, band energies, envelope peaks)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (5.0, 200.0),
    (200.0, 1000.0),
    (1000.0, 3500.0),
    (3500.0, 5000.0),
)


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for time, spectral-band, and envelope feature extraction."""

    fs: float = 10000.0
    n_fft: int = 4096
    full_scale_g: float = 8.0
    bands: tuple[tuple[float, float], ...] = DEFAULT_BANDS_HZ
    env_freq_range: tuple[float, float] = (5.0, 300.0)
    n_env_peaks: int = 3


@dataclass(frozen=True)
class VibrationFeatures:
    """Extracted vibration features for a single signal window."""

    rms: float
    kurtosis: float
    crest_factor: float
    band_energies: tuple[float, ...]
    env_peak_mags: tuple[float, ...]
    env_peak_freqs_hz: tuple[float, ...]

    def to_vector(self) -> np.ndarray:
        """Flatten all features into a 1D float32 vector."""
        return np.array(
            [
                self.rms,
                self.kurtosis,
                self.crest_factor,
                *self.band_energies,
                *self.env_peak_mags,
                *self.env_peak_freqs_hz,
            ],
            dtype=np.float32,
        )


def _hann_fft_power(x: np.ndarray, n_fft: int) -> np.ndarray:
    """Compute single-sided scaled power spectrum |X[k]|^2 / (N^2) with Hann window."""
    n = len(x)
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n))
    # Coherent gain correction (2.0 for Hann) so sine amplitude is preserved
    xw = np.zeros(n_fft, dtype=np.float64)
    xw[:n] = x * win
    spec = np.fft.rfft(xw)
    # Power normalized by (n * 0.5)^2 for single-sided bins
    scale = (n * 0.5) ** 2
    power = (np.abs(spec) ** 2) / max(scale, 1e-12)
    # Double interior bins for single-sided energy
    if len(power) > 2:
        power[1:-1] *= 2.0
    return power


def extract_features(
    signal: np.ndarray,
    config: FeatureConfig | None = None,
) -> VibrationFeatures:
    """Extract RMS, kurtosis, crest factor, band energies, and envelope spectrum peaks."""
    cfg = config or FeatureConfig()
    arr = np.asarray(signal, dtype=np.float64).ravel()
    if len(arr) == 0:
        raise ValueError("Input signal must be non-empty.")

    # Use up to n_fft samples so time-domain and FFT-domain operate on the same block
    n = min(len(arr), cfg.n_fft)
    x = arr[:n]

    # 1. Time-domain features
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    crest_factor = float(peak / rms) if rms > 1e-9 else 0.0

    mean = float(np.mean(x))
    centered = x - mean
    var = float(np.mean(centered**2))
    if var > 1e-12:
        m4 = float(np.mean(centered**4))
        kurtosis = float(m4 / (var**2))
    else:
        kurtosis = 0.0

    # 2. Spectral band energies
    power = _hann_fft_power(centered, cfg.n_fft)
    df = cfg.fs / cfg.n_fft
    band_energies: list[float] = []
    for f_lo, f_hi in cfg.bands:
        k_lo = max(1, int(np.ceil(f_lo / df)))
        k_hi = min(len(power) - 1, int(np.floor(f_hi / df)))
        if k_hi >= k_lo:
            # Divide by 2 for Parseval-consistent RMS^2 units
            band_energies.append(float(0.5 * np.sum(power[k_lo : k_hi + 1])))
        else:
            band_energies.append(0.0)

    # 3. Envelope spectrum peaks (full-wave rectified zero-mean signal -> DC-removed -> FFT)
    rect = np.abs(centered)
    rect_zm = rect - float(np.mean(rect))
    env_power = _hann_fft_power(rect_zm, cfg.n_fft)
    # Single-sided amplitude spectrum of envelope
    env_mag = np.sqrt(np.maximum(env_power, 0.0))

    k_env_lo = max(1, int(np.ceil(cfg.env_freq_range[0] / df)))
    k_env_hi = min(len(env_mag) - 1, int(np.floor(cfg.env_freq_range[1] / df)))

    if k_env_hi >= k_env_lo:
        sub = env_mag[k_env_lo : k_env_hi + 1]
        # Local maxima (or endpoints if monotonic)
        local_peaks: list[tuple[float, int]] = []
        for idx in range(len(sub)):
            left = sub[idx - 1] if idx > 0 else -1.0
            right = sub[idx + 1] if idx < len(sub) - 1 else -1.0
            if sub[idx] >= left and sub[idx] >= right:
                local_peaks.append((float(sub[idx]), k_env_lo + idx))
        local_peaks.sort(key=lambda item: item[0], reverse=True)
        top = local_peaks[: cfg.n_env_peaks]
    else:
        top = []

    while len(top) < cfg.n_env_peaks:
        top.append((0.0, 0))

    env_peak_mags = tuple(m for m, _ in top)
    env_peak_freqs_hz = tuple(float(k * df) for _, k in top)

    return VibrationFeatures(
        rms=rms,
        kurtosis=kurtosis,
        crest_factor=crest_factor,
        band_energies=tuple(band_energies),
        env_peak_mags=env_peak_mags,
        env_peak_freqs_hz=env_peak_freqs_hz,
    )


def extract_features_batch(
    windows: np.ndarray,
    config: FeatureConfig | None = None,
) -> np.ndarray:
    """Extract feature vectors for a 2D array of windows `(n_windows, n_samples)`."""
    if windows.ndim != 2:
        raise ValueError("Expected 2D array of shape (n_windows, n_samples).")
    return np.stack([extract_features(w, config=config).to_vector() for w in windows], axis=0)
