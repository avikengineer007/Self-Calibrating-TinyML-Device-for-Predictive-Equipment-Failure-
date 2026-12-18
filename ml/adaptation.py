"""Operating-mode detection, per-mode baselines, EWMA/conformal thresholds, and Health/RUL."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from sim.machine import OPERATING_MODES, OperatingModeName, get_operating_mode


def detect_operating_mode(signal_g: np.ndarray, fs: float = 10000.0) -> OperatingModeName:
    """Detect operating mode (`idle`, `nominal`, `heavy_load`) from 1X shaft frequency peak."""
    arr = np.asarray(signal_g, dtype=np.float64).ravel()
    arr = arr - np.mean(arr)
    n = len(arr)
    if n < 64:
        return "nominal"
    win = np.hanning(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(arr * win))
    band = (freqs >= 8.0) & (freqs <= 60.0)
    if not np.any(band):
        return "nominal"
    band_freqs = freqs[band]
    peak_hz = float(band_freqs[int(np.argmax(mag[band]))])

    best_mode: OperatingModeName = "nominal"
    best_dist = float("inf")
    for mode in OPERATING_MODES:
        dist = abs(peak_hz - get_operating_mode(mode).shaft_hz)
        if dist < best_dist:
            best_dist = dist
            best_mode = mode
    return best_mode


@dataclass
class ModeBaseline:
    """Per-mode normal baseline statistics and split-conformal calibration scores."""

    mode: OperatingModeName
    rms_mean: float
    rms_std: float
    conformal_scores: np.ndarray
    conformal_alpha: float = 0.02

    @property
    def conformal_threshold(self) -> float:
        q = min(max(1.0 - self.conformal_alpha, 0.5), 0.999)
        return float(np.quantile(self.conformal_scores, q))

    def conformal_p_value(self, score: float) -> float:
        n = len(self.conformal_scores)
        count_ge = int(np.sum(self.conformal_scores >= score))
        return float((1 + count_ge) / (1 + n))


@dataclass(frozen=True)
class AdaptationStatus:
    """Output of per-mode adaptive thresholding, health index, and RUL estimator."""

    mode: OperatingModeName
    ewma_score: float
    conformal_threshold: float
    conformal_p_value: float
    is_anomalous: bool
    health_index: float
    rul_windows: float | None


class AdaptiveHealthMonitor:
    """Maintains per-mode baselines, EWMA/conformal thresholds, Health Index, and RUL trend."""

    def __init__(
        self,
        ewma_alpha: float = 0.30,
        conformal_alpha: float = 0.02,
        history_len: int = 20,
        failure_hi_thresh: float = 20.0,
    ) -> None:
        self.ewma_alpha = float(ewma_alpha)
        self.conformal_alpha = float(conformal_alpha)
        self.failure_hi_thresh = float(failure_hi_thresh)
        self._baselines: dict[OperatingModeName, ModeBaseline] = {}
        self._ewma_by_mode: dict[OperatingModeName, float] = {}
        self._hi_hist: deque[float] = deque(maxlen=history_len)

    def fit_mode_baseline(
        self,
        mode: OperatingModeName,
        normal_rms: np.ndarray,
        normal_scores: np.ndarray,
    ) -> ModeBaseline:
        bl = ModeBaseline(
            mode=mode,
            rms_mean=float(np.mean(normal_rms)),
            rms_std=max(float(np.std(normal_rms)), 1e-6),
            conformal_scores=np.sort(np.asarray(normal_scores, dtype=np.float64)),
            conformal_alpha=self.conformal_alpha,
        )
        self._baselines[mode] = bl
        self._ewma_by_mode[mode] = float(np.median(normal_scores))
        return bl

    def update(self, mode: OperatingModeName, raw_score: float) -> AdaptationStatus:
        if mode not in self._baselines:
            raise KeyError(f"No baseline fitted for mode {mode!r}.")
        bl = self._baselines[mode]
        prev_ewma = self._ewma_by_mode.get(mode, float(np.median(bl.conformal_scores)))
        ewma = self.ewma_alpha * float(raw_score) + (1.0 - self.ewma_alpha) * prev_ewma
        self._ewma_by_mode[mode] = ewma

        thresh = bl.conformal_threshold
        p_val = bl.conformal_p_value(ewma)
        is_anom = (ewma > thresh) or (p_val <= self.conformal_alpha)

        # Health index: 100% at or below normal median, decaying smoothly above threshold
        norm_ratio = ewma / max(thresh, 1e-6)
        hi = float(np.clip(100.0 * np.exp(-0.8 * max(norm_ratio - 0.85, 0.0)), 0.0, 100.0))
        self._hi_hist.append(hi)

        # Simple linear RUL trend on recent Health Index history
        rul: float | None = None
        if hi <= self.failure_hi_thresh:
            rul = 0.0
        elif len(self._hi_hist) >= 4:
            y = np.array(self._hi_hist, dtype=np.float64)
            x = np.arange(len(y), dtype=np.float64)
            dx = x - np.mean(x)
            slope = float(np.sum(dx * (y - np.mean(y))) / max(np.sum(dx * dx), 1e-12))
            if slope < -0.25:
                rul = float((hi - self.failure_hi_thresh) / abs(slope))

        return AdaptationStatus(
            mode=mode,
            ewma_score=ewma,
            conformal_threshold=thresh,
            conformal_p_value=p_val,
            is_anomalous=is_anom,
            health_index=hi,
            rul_windows=rul,
        )
