# Self-Calibrating TinyML Device for Predictive Equipment Failure

A Python digital twin and labelled dataset generator for rotating-machine vibration monitoring under varying operating modes, bearing faults, and injectable sensor drift.

## Repository Layout

```text
├── sim/                    # Python digital twin & dataset generator
│   ├── __init__.py
│   ├── bearing.py          # Bearing geometry, BPFO/BPFI/BSF/FTF & impulse-resonance model
│   ├── machine.py          # Rotating machine baseline & 3 operating modes
│   ├── sensor.py           # Injectable sensor drift (bias walk, scale, temp coeff) & noise
│   ├── twin.py             # High-level DigitalTwin orchestrator
│   ├── dataset.py          # Labelled windowed dataset generator (NPZ + CSV manifest)
│   └── plots.py            # Diagnostic time/FFT/envelope/drift plots
├── data/                   # Real-world dataset loaders (resampled to 10 kHz device rate)
│   ├── __init__.py
│   ├── resampling.py       # Polyphase resampling & windowing (10 kHz device rate)
│   ├── cwru.py             # CWRU bearing loader (fault-ful data excluded from train)
│   └── ims.py              # NASA IMS run-to-failure loader (chronological healthy-only train)
├── tests/                  # Pytest unit & integration tests
│   ├── test_bearing.py
│   ├── test_machine.py
│   ├── test_sensor.py
│   ├── test_twin_and_dataset.py
│   └── test_data_loaders.py
├── tinyml/                 # (Scaffold) TinyML models, self-calibration & quantization
├── firmware/               # (Scaffold) Edge MCU inference & sensor acquisition
├── docs/                   # Project documentation & Data Card (docs/DATA_CARD.md)
├── pyproject.toml
└── requirements.txt
```

## Quickstart

### 1. Run Unit Tests

```bash
python -m pytest
```

### 2. Generate Diagnostic Plots

```bash
python -m sim.plots --out-dir sim/outputs/plots
```

### 3. Generate a Labelled Dataset

```bash
python -m sim.dataset --out-dir sim/outputs/datasets --duration 2.0 --window-sec 0.5 --hop-sec 0.25
```

This writes `dataset.npz` (containing `X_sensor`, `X_clean`, `temperature`, `y_fault`, `y_mode`, `y_drift`, and metadata) along with `manifest.csv` describing every window.
