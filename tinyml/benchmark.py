"""Benchmark StatisticalGate and INT8Autoencoder against IsolationForest and OneClassSVM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.svm import OneClassSVM

from sim.dataset import generate_dataset
from tinyml.anomaly import INT8Autoencoder, Standardizer, StatisticalGate
from tinyml.features import FeatureConfig, extract_features_batch
from tinyml.tflite_export import build_tflite_flatbuffer, export_tflite_micro


@dataclass(frozen=True)
class BenchmarkResult:
    """Evaluation and resource metrics for a single anomaly detector."""

    model_name: str
    f1: float
    auroc: float
    far_per_day: float
    flash_bytes: int
    ram_bytes: int
    latency_ms: float


def _measure_latency_ms(fn, X: np.ndarray, n_iters: int = 200) -> float:
    sample = X[:1]
    # Warmup
    for _ in range(10):
        fn(sample)
    t0 = time.perf_counter()
    for i in range(n_iters):
        fn(X[i % len(X) : (i % len(X)) + 1])
    elapsed = time.perf_counter() - t0
    return (elapsed / n_iters) * 1000.0


def run_benchmark(
    out_dir: str | Path = "sim/outputs/models",
    c_dir: str | Path = "firmware",
    hop_sec: float = 0.25,
    seed: int = 42,
) -> list[BenchmarkResult]:
    """Train all detectors on normal-only data, benchmark on held-out test, and export TFLite Micro."""
    train_bundle = generate_dataset(
        fs=10000.0,
        duration_s=2.0,
        window_sec=0.5,
        hop_sec=hop_sec,
        fault_types=("healthy",),
        drift_profiles=("none",),
        runs_per_combo=8,
        seed=seed,
    )
    test_bundle = generate_dataset(
        fs=10000.0,
        duration_s=2.0,
        window_sec=0.5,
        hop_sec=hop_sec,
        fault_severities=(0.15, 0.4, 0.9),
        drift_profiles=("none",),
        runs_per_combo=3,
        seed=seed + 1000,
    )

    cfg = FeatureConfig(fs=10000.0, n_fft=4096, full_scale_g=8.0)
    X_train_raw = extract_features_batch(train_bundle.X_sensor, config=cfg)
    X_test_raw = extract_features_batch(test_bundle.X_sensor, config=cfg)
    y_test = (test_bundle.y_fault != 0).astype(np.int64)

    # Fit standardizer strictly on normal-only training data
    scaler = Standardizer.fit(X_train_raw)
    X_train = scaler.transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    windows_per_day = 86400.0 / hop_sec

    # 1. Statistical Gate
    gate = StatisticalGate(reg_eps=1e-2, quantile=0.985).fit(X_train)

    # 2. INT8 Autoencoder
    ae = INT8Autoencoder(in_dim=X_train.shape[1], hidden_dim=16, latent_dim=6, epochs=150, quantile=0.985, seed=seed)
    ae.fit(X_train)

    out_path = Path(out_dir)
    c_path = Path(c_dir)
    _, _, _, tflite_bytes = export_tflite_micro(
        ae,
        tflite_path=out_path / "ae_int8.tflite",
        c_header_path=c_path / "ae_model_data.h",
        c_source_path=c_path / "ae_model_data.c",
    )

    # 3. Isolation Forest (normal-only fit)
    iso = IsolationForest(n_estimators=100, contamination=0.015, random_state=seed).fit(X_train)

    # 4. One-Class SVM (normal-only fit)
    ocsvm = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(X_train)

    results: list[BenchmarkResult] = []

    def _eval_model(name: str, scores: np.ndarray, preds: np.ndarray, flash: int, ram: int, lat_fn) -> None:
        f1 = float(f1_score(y_test, preds, zero_division=0))
        auroc = float(roc_auc_score(y_test, scores))
        normal_mask = y_test == 0
        fpr = float(np.mean(preds[normal_mask] == 1)) if np.any(normal_mask) else 0.0
        far_day = fpr * windows_per_day
        lat_ms = _measure_latency_ms(lat_fn, X_test)
        results.append(
            BenchmarkResult(
                model_name=name,
                f1=f1,
                auroc=auroc,
                far_per_day=far_day,
                flash_bytes=flash,
                ram_bytes=ram,
                latency_ms=lat_ms,
            )
        )

    _eval_model(
        "StatisticalGate",
        gate.score_samples(X_test),
        gate.predict(X_test),
        gate.flash_bytes(),
        gate.ram_bytes(),
        gate.predict,
    )
    _eval_model(
        "INT8_Autoencoder",
        ae.score_samples(X_test),
        ae.predict(X_test),
        tflite_bytes,
        ae.ram_bytes(),
        ae.predict,
    )
    _eval_model(
        "IsolationForest",
        -iso.decision_function(X_test),
        (iso.predict(X_test) == -1).astype(np.int64),
        len(pickle.dumps(iso)),
        len(pickle.dumps(iso)) + 4096,
        iso.predict,
    )
    _eval_model(
        "OneClassSVM",
        -ocsvm.decision_function(X_test),
        (ocsvm.predict(X_test) == -1).astype(np.int64),
        len(pickle.dumps(ocsvm)),
        len(pickle.dumps(ocsvm)) + 4096,
        ocsvm.predict,
    )

    return results


def main() -> None:
    results = run_benchmark()
    print(f"{'Model':<18} {'F1':>6} {'AUROC':>7} {'FAR/day':>10} {'Flash(B)':>10} {'RAM(B)':>9} {'Lat(ms)':>9}")
    print("-" * 74)
    for r in results:
        print(
            f"{r.model_name:<18} {r.f1:>6.3f} {r.auroc:>7.4f} "
            f"{r.far_per_day:>10.1f} {r.flash_bytes:>10d} {r.ram_bytes:>9d} {r.latency_ms:>9.4f}"
        )


if __name__ == "__main__":
    main()
