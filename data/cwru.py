"""Loader for the Case Western Reserve University (CWRU) Bearing Dataset.

Enforces the project split invariant: fault-ful recordings are strictly excluded from
the `train` split (assigned only to `val` or `test`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

import numpy as np
from scipy.io import loadmat

from data.resampling import DEVICE_SAMPLING_RATE_HZ, resample_signal, window_signal

CWRUFaultType = Literal["healthy", "inner_race", "ball", "outer_race"]


@dataclass(frozen=True)
class CWRURecord:
    """Metadata for a single CWRU .mat recording."""

    file_path: Path
    file_id: str
    fault_type: CWRUFaultType
    fault_diameter_mils: float
    src_fs: float
    channel: str
    rpm: float | None = None


# Standard CWRU 12k/48k Drive-End & Normal Baseline catalog mapping
_CWRU_CATALOG: dict[str, tuple[CWRUFaultType, float, float]] = {
    # Normal baseline (48 kHz)
    "97": ("healthy", 0.0, 48000.0),
    "98": ("healthy", 0.0, 48000.0),
    "99": ("healthy", 0.0, 48000.0),
    "100": ("healthy", 0.0, 48000.0),
    # 12k Drive-End 0.007" faults (IR, Ball, OR@6:00)
    "105": ("inner_race", 7.0, 12000.0),
    "106": ("inner_race", 7.0, 12000.0),
    "107": ("inner_race", 7.0, 12000.0),
    "108": ("inner_race", 7.0, 12000.0),
    "118": ("ball", 7.0, 12000.0),
    "119": ("ball", 7.0, 12000.0),
    "120": ("ball", 7.0, 12000.0),
    "121": ("ball", 7.0, 12000.0),
    "130": ("outer_race", 7.0, 12000.0),
    "131": ("outer_race", 7.0, 12000.0),
    "132": ("outer_race", 7.0, 12000.0),
    "133": ("outer_race", 7.0, 12000.0),
    # 12k Drive-End 0.014" faults
    "169": ("inner_race", 14.0, 12000.0),
    "170": ("inner_race", 14.0, 12000.0),
    "171": ("inner_race", 14.0, 12000.0),
    "172": ("inner_race", 14.0, 12000.0),
    "185": ("ball", 14.0, 12000.0),
    "186": ("ball", 14.0, 12000.0),
    "187": ("ball", 14.0, 12000.0),
    "188": ("ball", 14.0, 12000.0),
    "197": ("outer_race", 14.0, 12000.0),
    "198": ("outer_race", 14.0, 12000.0),
    "199": ("outer_race", 14.0, 12000.0),
    "200": ("outer_race", 14.0, 12000.0),
    # 12k Drive-End 0.021" faults
    "209": ("inner_race", 21.0, 12000.0),
    "210": ("inner_race", 21.0, 12000.0),
    "211": ("inner_race", 21.0, 12000.0),
    "212": ("inner_race", 21.0, 12000.0),
    "222": ("ball", 21.0, 12000.0),
    "223": ("ball", 21.0, 12000.0),
    "224": ("ball", 21.0, 12000.0),
    "225": ("ball", 21.0, 12000.0),
    "234": ("outer_race", 21.0, 12000.0),
    "235": ("outer_race", 21.0, 12000.0),
    "236": ("outer_race", 21.0, 12000.0),
    "237": ("outer_race", 21.0, 12000.0),
}


def _infer_record_from_filename(path: Path) -> tuple[str, CWRUFaultType, float, float]:
    stem = path.stem
    digits = re.findall(r"\d+", stem)
    file_id = digits[0].lstrip("0") or "0" if digits else stem
    if file_id in _CWRU_CATALOG:
        fault_type, diam, src_fs = _CWRU_CATALOG[file_id]
        return file_id, fault_type, diam, src_fs

    lower = stem.lower()
    src_fs = 48000.0 if "48k" in lower or "normal" in lower else 12000.0
    if "normal" in lower or "healthy" in lower:
        return file_id, "healthy", 0.0, src_fs
    if "ir" in lower or "inner" in lower:
        return file_id, "inner_race", 7.0, src_fs
    if "or" in lower or "outer" in lower:
        return file_id, "outer_race", 7.0, src_fs
    if "ball" in lower or re.search(r"(^|_)b\d*", lower):
        return file_id, "ball", 7.0, src_fs
    raise ValueError(f"Cannot infer CWRU fault metadata from filename {path.name!r}.")


def _extract_channel(mat_data: dict, preferred_suffix: str = "DE_time") -> tuple[str, np.ndarray, float | None]:
    signal_key = None
    for key in mat_data:
        if key.endswith(preferred_suffix):
            signal_key = key
            break
    if signal_key is None:
        for key in mat_data:
            if key.endswith("_time"):
                signal_key = key
                break
    if signal_key is None:
        raise KeyError(f"No vibration '*_time' channel found in .mat keys: {list(mat_data.keys())}")

    rpm = None
    for key, val in mat_data.items():
        if key.endswith("RPM"):
            rpm = float(np.asarray(val).ravel()[0])
            break

    return signal_key, np.asarray(mat_data[signal_key], dtype=np.float64).ravel(), rpm


class CWRULoader:
    """Load and resample CWRU .mat recordings with healthy-only training splits."""

    def __init__(
        self,
        root_dir: str | Path,
        target_fs: float = DEVICE_SAMPLING_RATE_HZ,
        preferred_channel: str = "DE_time",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.target_fs = float(target_fs)
        self.preferred_channel = preferred_channel

    def discover_records(self) -> list[CWRURecord]:
        """Discover all `.mat` files under `root_dir` and infer their CWRU metadata."""
        if not self.root_dir.exists():
            raise FileNotFoundError(f"CWRU root_dir does not exist: {self.root_dir}")

        records: list[CWRURecord] = []
        for mat_path in sorted(self.root_dir.rglob("*.mat")):
            file_id, fault_type, diam, src_fs = _infer_record_from_filename(mat_path)
            mat_data = loadmat(mat_path)
            channel, _, rpm = _extract_channel(mat_data, self.preferred_channel)
            records.append(
                CWRURecord(
                    file_path=mat_path,
                    file_id=file_id,
                    fault_type=fault_type,
                    fault_diameter_mils=diam,
                    src_fs=src_fs,
                    channel=channel,
                    rpm=rpm,
                )
            )
        return records

    @staticmethod
    def assign_split(record: CWRURecord) -> Literal["train", "val", "test"]:
        """Assign split while strictly keeping all fault-ful data out of `train`.

        - Healthy recordings: split across train (first ~60% by ID) / val / test.
        - Fault-ful recordings: never assigned to `train`; 7-mil -> `val`, >7-mil or odd -> `test`.
        """
        if record.fault_type == "healthy":
            # Deterministic split for healthy baseline files
            num = sum(ord(c) for c in record.file_id) % 5
            if num in (0, 1, 2):
                return "train"
            if num == 3:
                return "val"
            return "test"

        # Fault-ful data: strictly out of training
        if record.fault_diameter_mils <= 7.0 and (sum(ord(c) for c in record.file_id) % 2 == 0):
            return "val"
        return "test"

    def load_windows(
        self,
        window_sec: float = 0.5,
        hop_sec: float = 0.25,
    ) -> dict[str, object]:
        """Load, resample to `target_fs`, window, and label all discovered CWRU files."""
        records = self.discover_records()
        if not records:
            raise FileNotFoundError(f"No .mat files found under {self.root_dir}")

        windows_list: list[np.ndarray] = []
        fault_labels: list[str] = []
        splits: list[str] = []
        metadata: list[dict[str, object]] = []

        for rec in records:
            mat_data = loadmat(rec.file_path)
            _, raw_sig, _ = _extract_channel(mat_data, self.preferred_channel)
            resampled = resample_signal(raw_sig, src_fs=rec.src_fs, dst_fs=self.target_fs)
            wins = window_signal(resampled, fs=self.target_fs, window_sec=window_sec, hop_sec=hop_sec)
            if len(wins) == 0:
                continue

            split = self.assign_split(rec)
            if rec.fault_type != "healthy" and split == "train":
                raise AssertionError("Invariant violated: fault-ful CWRU data assigned to train.")

            windows_list.append(wins)
            fault_labels.extend([rec.fault_type] * len(wins))
            splits.extend([split] * len(wins))
            for idx in range(len(wins)):
                metadata.append(
                    {
                        "file_id": rec.file_id,
                        "file_name": rec.file_path.name,
                        "fault_type": rec.fault_type,
                        "fault_diameter_mils": rec.fault_diameter_mils,
                        "src_fs": rec.src_fs,
                        "target_fs": self.target_fs,
                        "rpm": rec.rpm,
                        "split": split,
                        "window_idx": idx,
                    }
                )

        X = np.concatenate(windows_list, axis=0)
        y_fault = np.array(fault_labels)
        split_arr = np.array(splits)

        # Final programmatic guard
        train_mask = split_arr == "train"
        if np.any(y_fault[train_mask] != "healthy"):
            raise AssertionError("Fault-ful data leaked into CWRU train split.")

        return {
            "X": X,
            "y_fault": y_fault,
            "split": split_arr,
            "fs": self.target_fs,
            "metadata": metadata,
        }
