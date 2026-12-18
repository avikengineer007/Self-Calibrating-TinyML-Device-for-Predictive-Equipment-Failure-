"""Unit and integration tests for StatisticalGate, INT8Autoencoder, TFLite export, and benchmark."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tinyml.anomaly import INT8Autoencoder, Standardizer, StatisticalGate
from tinyml.benchmark import run_benchmark
from tinyml.tflite_export import build_tflite_flatbuffer, export_tflite_micro


def test_statistical_gate_and_int8_autoencoder_normal_only():
    rng = np.random.default_rng(42)
    X_normal = rng.normal(0.0, 1.0, size=(200, 13)).astype(np.float32)
    X_anom = rng.normal(4.0, 1.5, size=(50, 13)).astype(np.float32)

    scaler = Standardizer.fit(X_normal)
    X_n = scaler.transform(X_normal)
    X_a = scaler.transform(X_anom)

    gate = StatisticalGate().fit(X_n)
    assert np.mean(gate.score_samples(X_a)) > np.mean(gate.score_samples(X_n))
    assert gate.flash_bytes() < 1024
    assert gate.ram_bytes() < 1024

    ae = INT8Autoencoder(in_dim=13, hidden_dim=16, latent_dim=6, epochs=40, seed=42).fit(X_n)
    assert all(ql.w_int8.dtype == np.int8 for ql in ae.q_layers_)
    assert all(ql.b_int32.dtype == np.int32 for ql in ae.q_layers_)
    assert np.mean(ae.score_samples(X_a)) > np.mean(ae.score_samples(X_n))


def test_tflite_flatbuffer_and_c_array_compiles(tmp_path: Path):
    rng = np.random.default_rng(7)
    X_normal = rng.normal(0.0, 1.0, size=(120, 13)).astype(np.float32)
    ae = INT8Autoencoder(in_dim=13, epochs=20, seed=7).fit(X_normal)

    tfl_bytes = build_tflite_flatbuffer(ae)
    assert len(tfl_bytes) > 512
    assert tfl_bytes[4:8] == b"TFL3"

    tfl_p, hdr_p, src_p, size = export_tflite_micro(
        ae,
        tflite_path=tmp_path / "ae_int8.tflite",
        c_header_path=tmp_path / "ae_model_data.h",
        c_source_path=tmp_path / "ae_model_data.c",
    )
    assert tfl_p.exists() and hdr_p.exists() and src_p.exists()
    assert size == len(tfl_bytes)

    # Compile ae_model_data.c into an object file to verify valid C syntax
    obj_p = tmp_path / "ae_model_data.o"
    if shutil.which("gcc"):
        cmd = ["gcc", "-c", str(src_p), "-o", str(obj_p)]
    elif shutil.which("clang"):
        cmd = ["clang", "-c", str(src_p), "-o", str(obj_p)]
    else:
        cmd = [sys.executable, "-m", "ziglang", "cc", "-c", str(src_p), "-o", str(obj_p)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"C model data failed to compile:\n{proc.stderr}"
    assert obj_p.exists()


def test_benchmark_runs_against_baselines(tmp_path: Path):
    results = run_benchmark(
        out_dir=tmp_path / "models",
        c_dir=tmp_path / "fw",
        hop_sec=0.25,
        seed=42,
    )
    names = [r.model_name for r in results]
    assert names == ["StatisticalGate", "INT8_Autoencoder", "IsolationForest", "OneClassSVM"]
    for r in results:
        assert 0.0 <= r.f1 <= 1.0
        assert 0.5 <= r.auroc <= 1.0
        assert r.far_per_day >= 0.0
        assert r.flash_bytes > 0
        assert r.ram_bytes > 0
        assert r.latency_ms > 0.0
