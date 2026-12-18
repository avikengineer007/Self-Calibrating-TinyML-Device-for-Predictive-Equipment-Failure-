"""Loader for the NASA IMS Bearing Run-to-Failure Dataset.

Enforces chronological splitting so that only early healthy baseline snapshots enter
`train`, while transition/degradation and failure snapshots go strictly to `val`/`test`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import Literal

import numpy as np

from data.resampling import DEVICE_SAMPLING_RATE_HZ, resample_signal, window_signal

_TIMESTAMP_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")


@dataclass(frozen=True)
class IMSRunConfig:
    """Configuration for a NASA IMS run-to-failure bearing test set."""

    src_fs: float = 20480.0
    channel_idx: int = 0
    train_end_frac: float = 0.30   # Strictly healthy baseline phase
    val_end_frac: float = 0.55     # Transition / incipient phase (out of training)

    def __post_init__(self) -> None:
        if not (0.0 < self.train_end_frac < self.val_end_frac < 1.0):
            raise ValueError("Require 0 < train_end_frac < val_end_frac < 1.")


def _parse_ims_timestamp(name: str) -> datetime:
    return datetime.strptime(name, "%Y.%m.%d.%H.%M.%S")


class NASAIMSLoader:
    """Load, chronologically sort, resample, and split NASA IMS run-to-failure files."""

    def __init__(
        self,
        run_dir: str | Path,
        target_fs: float = DEVICE_SAMPLING_RATE_HZ,
        config: IMSRunConfig | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.target_fs = float(target_fs)
        self.config = config or IMSRunConfig()

    def discover_snapshots(self) -> list[Path]:
        """Return snapshot files sorted chronologically by `YYYY.MM.DD.HH.MM.SS`."""
        if not self.run_dir.exists():
            raise FileNotFoundError(f"IMS run_dir does not exist: {self.run_dir}")

        files = [
            p for p in self.run_dir.iterdir()
            if p.is_file() and _TIMESTAMP_RE.match(p.name)
        ]
        if not files:
            raise FileNotFoundError(f"No IMS timestamped snapshot files found in {self.run_dir}")

        files.sort(key=lambda p: _parse_ims_timestamp(p.name))
        return files

    def assign_split_and_phase(self, idx: int, total: int) -> tuple[Literal["train", "val", "test"], str]:
        """Assign chronological split and health phase, keeping fault-ful data out of `train`."""
        frac = idx / max(total - 1, 1)
        if frac < self.config.train_end_frac:
            return "train", "healthy"
        if frac < self.config.val_end_frac:
            return "val", "incipient_or_transition"
        return "test", "degradation_to_failure"

    def load_windows(
        self,
        window_sec: float = 0.5,
        hop_sec: float = 0.25,
        max_files: int | None = None,
    ) -> dict[str, object]:
        """Load snapshots, extract channel, resample to `target_fs`, and window."""
        files = self.discover_snapshots()
        if max_files is not None:
            files = files[:max_files]

        total = len(files)
        windows_list: list[np.ndarray] = []
        phases: list[str] = []
        splits: list[str] = []
        progress_list: list[float] = []
        metadata: list[dict[str, object]] = []

        for idx, path in enumerate(files):
            arr = np.loadtxt(path, dtype=np.float64)
            if arr.ndim == 1:
                sig = arr
            else:
                if self.config.channel_idx >= arr.shape[1]:
                    raise IndexError(
                        f"channel_idx={self.config.channel_idx} out of bounds for {path.name} with {arr.shape[1]} cols."
                    )
                sig = arr[:, self.config.channel_idx]

            resampled = resample_signal(sig, src_fs=self.config.src_fs, dst_fs=self.target_fs)
            wins = window_signal(resampled, fs=self.target_fs, window_sec=window_sec, hop_sec=hop_sec)
            if len(wins) == 0:
                continue

            split, phase = self.assign_split_and_phase(idx, total)
            if split == "train" and phase != "healthy":
                raise AssertionError("Invariant violated: non-healthy IMS data assigned to train.")

            progress = idx / max(total - 1, 1)
            windows_list.append(wins)
            phases.extend([phase] * len(wins))
            splits.extend([split] * len(wins))
            progress_list.extend([progress] * len(wins))
            for w_idx in range(len(wins)):
                metadata.append(
                    {
                        "snapshot": path.name,
                        "snapshot_idx": idx,
                        "life_progress": round(progress, 5),
                        "phase": phase,
                        "split": split,
                        "channel_idx": self.config.channel_idx,
                        "src_fs": self.config.src_fs,
                        "target_fs": self.target_fs,
                        "window_idx": w_idx,
                    }
                )

        X = np.concatenate(windows_list, axis=0)
        phase_arr = np.array(phases)
        split_arr = np.array(splits)

        # Final programmatic guard
        if np.any(phase_arr[split_arr == "train"] != "healthy"):
            raise AssertionError("Fault-ful/degradation IMS data leaked into train split.")

        return {
            "X": X,
            "phase": phase_arr,
            "split": split_arr,
            "life_progress": np.array(progress_list, dtype=np.float32),
            "fs": self.target_fs,
            "metadata": metadata,
        }
