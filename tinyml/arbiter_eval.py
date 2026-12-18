"""Evaluation matrix for CalibrationArbiter across drift, fault, combined, and slow-fault scenarios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.bearing import BearingFaultType, synthesize_bearing_fault
from sim.dataset import DRIFT_PROFILES
from sim.machine import get_operating_mode, synthesize_machine_vibration
from sim.sensor import DriftConfig, apply_sensor_model, generate_temperature_profile
from tinyml.arbiter import ARBITER_CLASSES, ArbiterDecision, CalibrationArbiter


@dataclass(frozen=True)
class ScenarioMetrics:
    """Per-scenario arbiter accuracy, freeze rate, and failure summary."""

    scenario: str
    true_label: ArbiterDecision
    n_windows: int
    pred_counts: dict[str, int]
    freeze_rate_pct: float
    failures: list[str]


def _simulate_3axis_stream(
    n_windows: int,
    fs: float = 10000.0,
    window_sec: float = 0.5,
    fault_type: BearingFaultType = "healthy",
    severities: list[float] | None = None,
    drift_config: DriftConfig | None = None,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[float]]:
    """Simulate a 3-axis accelerometer stream (X radial, Y radial, Z axial) over `n_windows`."""
    rng = np.random.default_rng(seed)
    spec = get_operating_mode("nominal")
    win_len = int(round(window_sec * fs))
    total_len = n_windows * win_len
    t_all = np.arange(total_len, dtype=np.float64) / fs

    # Continuous temperature warm-up across all windows
    temp_all = generate_temperature_profile(
        t_all,
        base_temp_c=spec.ambient_temp_c,
        temp_rise_c=spec.temp_rise_c,
        rng=rng,
    )

    drift_cfg = drift_config or DriftConfig(noise_std=0.02)
    sev_list = severities or [1.0] * n_windows

    axes_windows: list[np.ndarray] = []
    temps_windows: list[float] = []

    for w_idx in range(n_windows):
        s = w_idx * win_len
        e = s + win_len
        t_win = t_all[s:e]
        temp_win = temp_all[s:e]

        base_x = synthesize_machine_vibration(t_win, mode="nominal", rng=rng)
        base_y = synthesize_machine_vibration(t_win, mode="nominal", rng=rng) * 0.9
        base_z = synthesize_machine_vibration(t_win, mode="nominal", rng=rng) * 0.45

        sev = sev_list[w_idx]
        fault_sig = synthesize_bearing_fault(
            t_win,
            shaft_hz=spec.shaft_hz,
            fault_type=fault_type,
            severity=sev,
            rng=rng,
        )

        clean_x = base_x + 1.00 * fault_sig
        clean_y = base_y + 0.70 * fault_sig
        clean_z = base_z + 0.15 * fault_sig

        sens_x, _ = apply_sensor_model(clean_x, t_win, temp_win, config=drift_cfg, rng=rng)
        sens_y, _ = apply_sensor_model(clean_y, t_win, temp_win, config=drift_cfg, rng=rng)
        sens_z, _ = apply_sensor_model(clean_z, t_win, temp_win, config=drift_cfg, rng=rng)

        axes_windows.append(np.stack([sens_x, sens_y, sens_z], axis=0))
        temps_windows.append(float(np.mean(temp_win)))

    return axes_windows, temps_windows


def run_evaluation_matrix(seed: int = 42) -> tuple[np.ndarray, list[ScenarioMetrics]]:
    """Run the 4-scenario evaluation matrix and return (confusion_matrix, scenario_metrics)."""
    # Baseline stats from healthy nominal without drift
    healthy_wins, _ = _simulate_3axis_stream(n_windows=4, fault_type="healthy", drift_config=DriftConfig(noise_std=0.02), seed=seed)
    base_rms = float(np.mean([np.sqrt(np.mean(w[0] ** 2)) for w in healthy_wins]))

    scenarios: list[tuple[str, ArbiterDecision, list[np.ndarray], list[float]]] = []

    # 1. Drift only (temp_coeff + combined)
    d_wins_1, d_temps_1 = _simulate_3axis_stream(
        n_windows=12, fault_type="healthy", drift_config=DRIFT_PROFILES["temp_coeff"], seed=seed + 1
    )
    d_wins_2, d_temps_2 = _simulate_3axis_stream(
        n_windows=12, fault_type="healthy", drift_config=DRIFT_PROFILES["combined"], seed=seed + 2
    )
    scenarios.append(("drift_only", "drift", d_wins_1 + d_wins_2, d_temps_1 + d_temps_2))

    # 2. Fault only (outer_race, inner_race, ball)
    f_wins_1, f_temps_1 = _simulate_3axis_stream(
        n_windows=8, fault_type="outer_race", severities=[1.0] * 8, seed=seed + 10
    )
    f_wins_2, f_temps_2 = _simulate_3axis_stream(
        n_windows=8, fault_type="inner_race", severities=[1.0] * 8, seed=seed + 11
    )
    f_wins_3, f_temps_3 = _simulate_3axis_stream(
        n_windows=8, fault_type="ball", severities=[1.0] * 8, seed=seed + 12
    )
    scenarios.append(("fault_only", "fault", f_wins_1 + f_wins_2 + f_wins_3, f_temps_1 + f_temps_2 + f_temps_3))

    # 3. Drift + Fault (combined drift + bearing faults)
    df_wins_1, df_temps_1 = _simulate_3axis_stream(
        n_windows=8, fault_type="outer_race", severities=[1.0] * 8, drift_config=DRIFT_PROFILES["combined"], seed=seed + 20
    )
    df_wins_2, df_temps_2 = _simulate_3axis_stream(
        n_windows=8, fault_type="inner_race", severities=[1.0] * 8, drift_config=DRIFT_PROFILES["temp_coeff"], seed=seed + 21
    )
    scenarios.append(("drift_plus_fault", "fault", df_wins_1 + df_wins_2, df_temps_1 + df_temps_2))

    # 4. Slow-fault-disguised-as-drift (gradual ramp from 0.05 -> 0.55 under mild thermal drift)
    slow_sevs = np.linspace(0.05, 0.55, 16).tolist()
    sf_wins, sf_temps = _simulate_3axis_stream(
        n_windows=16,
        fault_type="outer_race",
        severities=slow_sevs,
        drift_config=DRIFT_PROFILES["temp_coeff"],
        seed=seed + 30,
    )
    scenarios.append(("slow_fault_as_drift", "fault", sf_wins, sf_temps))

    # Confusion matrix: rows = true class (normal=0, drift=1, fault=2), cols = pred class
    cm = np.zeros((3, 3), dtype=np.int64)
    class_to_idx = {c: i for i, c in enumerate(ARBITER_CLASSES)}
    metrics_list: list[ScenarioMetrics] = []

    for name, true_lbl, wins, temps in scenarios:
        arbiter = CalibrationArbiter(baseline_rms_g=base_rms)
        pred_counts = {c: 0 for c in ARBITER_CLASSES}
        frozen_count = 0
        failures: list[str] = []

        for w_idx, (w, tc) in enumerate(zip(wins, temps)):
            ev = arbiter.step(w, mean_temp_c=tc)
            pred_counts[ev.decision] += 1
            if ev.calibration_frozen:
                frozen_count += 1
            cm[class_to_idx[true_lbl], class_to_idx[ev.decision]] += 1
            if ev.decision != true_lbl:
                failures.append(
                    f"win={w_idx}: pred={ev.decision} (true={true_lbl}), "
                    f"loc={ev.spectral_localisation:.2f}, kurt={ev.kurtosis:.2f}, "
                    f"t_corr={ev.temp_correlation:.2f}, uni={ev.cross_axis_uniformity:.2f}"
                )

        metrics_list.append(
            ScenarioMetrics(
                scenario=name,
                true_label=true_lbl,
                n_windows=len(wins),
                pred_counts=pred_counts,
                freeze_rate_pct=100.0 * frozen_count / max(len(wins), 1),
                failures=failures,
            )
        )

    return cm, metrics_list


def main() -> None:
    cm, metrics = run_evaluation_matrix()
    print("=== Arbiter Evaluation Matrix ===")
    for m in metrics:
        print(
            f"  {m.scenario:<22s} | true={m.true_label:<5s} | "
            f"pred={m.pred_counts} | freeze={m.freeze_rate_pct:5.1f}%"
        )
    print("\nConfusion Matrix (rows=true [normal, drift, fault], cols=pred [normal, drift, fault]):")
    print(cm)
    print("\nSample Failure Cases:")
    for m in metrics:
        if m.failures:
            print(f"  [{m.scenario}] {len(m.failures)}/{m.n_windows} misclassified; first 3:")
            for f in m.failures[:3]:
                print(f"    - {f}")


if __name__ == "__main__":
    main()
