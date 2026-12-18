# Data Card: Self-Calibrating TinyML Predictive Maintenance

## 1. Overview & Intended Use

This project combines a **physics-based Python Digital Twin** (`/sim`) with **real-world benchmark loaders** (`/data`) to develop and evaluate self-calibrating TinyML models for rotating-machine predictive maintenance.

- **Primary Training Regime**: Healthy-only baseline signals (both real and simulated) plus synthetic sensor-drift trajectories (`bias_walk`, `scale_change`, `temp_coeff`, `combined`) for self-calibration / domain adaptation.
- **Evaluation Regime**: Real-world bearing faults (CWRU) and chronological run-to-failure degradation (NASA IMS) are **strictly held out from training** (`val` / `test` only) to evaluate zero-shot or unsupervised anomaly/fault detection under realistic operating conditions.

---

## 2. Dataset Sources

| Dataset | Role | Original Sampling Rate | Resampled Device Rate | Format |
| :--- | :--- | :--- | :--- | :--- |
| **Digital Twin (`/sim`)** | Synthetic baseline, 3 modes, 3 bearing faults, 5 drift profiles | `10,000 Hz` | `10,000 Hz` | `.npz` + `manifest.csv` |
| **CWRU Bearing Data** (`data/cwru.py`) | Real bearing faults (Normal, Inner Race, Ball, Outer Race) across 0.007"–0.021" | `12,000 Hz` (DE/FE faults) & `48,000 Hz` (Normal baseline) | `10,000 Hz` | `.mat` (`*_time`, `*RPM`) |
| **NASA IMS Bearing** (`data/ims.py`) | Real run-to-failure vibration snapshots (`1st_test`, `2nd_test`, `3rd_test`) | `20,480 Hz` (20,480 pts / 1 s snapshot) | `10,000 Hz` | ASCII tab-delimited (`YYYY.MM.DD.HH.MM.SS`) |

---

## 3. Resampling & Windowing Protocol

All external datasets are aligned to the target edge device sampling rate (`DEVICE_SAMPLING_RATE_HZ = 10,000.0 Hz`) via `data.resampling.resample_signal`:

- **Anti-aliased polyphase resampling** (`scipy.signal.resample_poly`) with rational factor approximation (`Fraction(dst_fs / src_fs).limit_denominator(1000)`):
  - CWRU `12,000 Hz` → `10,000 Hz` (ratio `5 / 6`)
  - CWRU `48,000 Hz` → `10,000 Hz` (ratio `5 / 24`)
  - NASA IMS `20,480 Hz` → `10,000 Hz` (ratio `125 / 256`)
- **Windowing** (`data.resampling.window_signal`):
  - Default window length: `0.5 s` (`5,000` samples at `10,000 Hz`)
  - Default hop length: `0.25 s` (`2,500` samples, 50% overlap)
  - Stored as `float32` tensors of shape `(N, 5000)`.

---

## 4. Split Policy & Leakage Prevention

A core invariant across all real-world loaders is **zero fault-ful data in `train`**:

### A. Digital Twin (`/sim/dataset.py`)
- Split **by simulation `run_id`** (70% `train`, 15% `val`, 15% `test`) so overlapping windows from the same simulation run never span multiple splits.
- Supports both healthy-only pretraining subsets and full fault/drift evaluation benchmarks.

### B. CWRU Loader (`data/cwru.py`)
- **Normal / Healthy recordings (`fault_type == "healthy"`)**: Deterministic split by file ID (`~60% train`, `~20% val`, `~20% test`).
- **Fault-ful recordings (`inner_race`, `ball`, `outer_race`)**: **Strictly excluded from `train`**.
  - `val`: 0.007" (`7 mil`) faults with even file IDs.
  - `test`: Remaining 0.007" faults and all 0.014" / 0.021" faults.
- Enforced programmatically with runtime assertions (`y_fault[train_mask] == "healthy"`).

### C. NASA IMS Run-to-Failure Loader (`data/ims.py`)
- Snapshots are sorted **chronologically** by filename timestamp (`YYYY.MM.DD.HH.MM.SS`).
- **Chronological split** (no random shuffling across time):
  - `train` (`[0.00, 0.30)` of run life): Early healthy baseline only.
  - `val` (`[0.30, 0.55)` of run life): Incipient / transition phase (excluded from training).
  - `test` (`[0.55, 1.00]` of run life): Progressive degradation through failure.
- Enforced programmatically with runtime assertions (`phase[split == "train"] == "healthy"`).

---

## 5. Known Limitations & Caveats

1. **CWRU Sampling Rate Variations**: Some CWRU 48k Drive-End fault files exist in external mirrors; `CWRULoader` maps standard 12k/48k catalog IDs and falls back to filename hints (`48k`, `normal`). Always verify `src_fs` if using custom-renamed `.mat` files.
2. **NASA IMS Healthy Cutoff**: The default `train_end_frac = 0.30` is conservative for IMS Sets 1–3, where bearing degradation accelerates in the final 20–40% of life; adjust `IMSRunConfig(train_end_frac=...)` if analyzing a shorter or earlier-onset test.
3. **Domain Shift**: CWRU and NASA IMS rigs differ in shaft RPM, bearing geometry, and accelerometer mounting compared to the Digital Twin's default SKF 6205 model.
