"""Normal-only anomaly detectors: Statistical Gate and INT8-quantized Autoencoder."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch
import torch.nn as nn


@dataclass
class Standardizer:
    """Feature standardizer fitted strictly on normal-only training data."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X_normal: np.ndarray) -> "Standardizer":
        mean = np.mean(X_normal, axis=0).astype(np.float64)
        std = np.std(X_normal, axis=0).astype(np.float64)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float64) - self.mean) / self.std).astype(np.float32)


class StatisticalGate:
    """Mahalanobis-distance statistical gate fitted on normal-only features."""

    def __init__(self, reg_eps: float = 1e-3, quantile: float = 0.985) -> None:
        self.reg_eps = float(reg_eps)
        self.quantile = float(quantile)
        self.mean_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.threshold_: float = 0.0

    def fit(self, X_normal: np.ndarray) -> "StatisticalGate":
        X = np.asarray(X_normal, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        cov = np.cov(X, rowvar=False) + self.reg_eps * np.eye(X.shape[1])
        self.inv_cov_ = np.linalg.inv(cov)
        scores = self.score_samples(X)
        self.threshold_ = float(np.quantile(scores, self.quantile))
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.inv_cov_ is None:
            raise RuntimeError("StatisticalGate must be fitted before scoring.")
        diff = np.asarray(X, dtype=np.float64) - self.mean_
        left = diff @ self.inv_cov_
        d2 = np.sum(left * diff, axis=1)
        return np.sqrt(np.maximum(d2, 0.0))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return 1 for anomaly, 0 for normal."""
        return (self.score_samples(X) > self.threshold_).astype(np.int64)

    def flash_bytes(self) -> int:
        assert self.mean_ is not None and self.inv_cov_ is not None
        return int(self.mean_.astype(np.float32).nbytes + self.inv_cov_.astype(np.float32).nbytes + 4)

    def ram_bytes(self) -> int:
        assert self.mean_ is not None
        return int(self.mean_.shape[0] * 4 * 2)  # diff + temp buffer


@dataclass
class QuantizedLayer:
    """Post-training statically quantized INT8 linear layer."""

    w_int8: np.ndarray      # (out_features, in_features), int8
    b_int32: np.ndarray     # (out_features,), int32
    w_scale: float
    in_scale: float
    in_zp: int
    out_scale: float
    out_zp: int
    relu: bool


class _AEModule(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 16, latent_dim: int = 6) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, latent_dim)
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, in_dim)
        self.relu = nn.ReLU()

    def forward_with_acts(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h1 = self.relu(self.fc1(x))
        h2 = self.relu(self.fc2(h1))
        h3 = self.relu(self.fc3(h2))
        out = self.fc4(h3)
        return out, [x, h1, h2, h3, out]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_acts(x)
        return out


def _calc_affine_qparams(arr: np.ndarray) -> tuple[float, int]:
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax - vmin < 1e-8:
        return 1e-4, 0
    scale = (vmax - vmin) / 255.0
    zp = int(np.clip(round(-128.0 - vmin / scale), -128, 127))
    return scale, zp


def _quantize_affine(arr: np.ndarray, scale: float, zp: int) -> np.ndarray:
    q = np.round(arr / scale) + zp
    return np.clip(q, -128, 127).astype(np.int8)


class INT8Autoencoder:
    """Compact MLP autoencoder trained on normal data and statically quantized to INT8."""

    def __init__(
        self,
        in_dim: int = 13,
        hidden_dim: int = 16,
        latent_dim: int = 6,
        epochs: int = 120,
        lr: float = 3e-3,
        quantile: float = 0.985,
        seed: int = 42,
    ) -> None:
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.lr = lr
        self.quantile = quantile
        self.seed = seed

        self.model_: _AEModule | None = None
        self.q_layers_: list[QuantizedLayer] = []
        self.in_scale_: float = 1.0
        self.in_zp_: int = 0
        self.out_scale_: float = 1.0
        self.out_zp_: int = 0
        self.threshold_: float = 0.0

    def fit(self, X_normal: np.ndarray) -> "INT8Autoencoder":
        torch.manual_seed(self.seed)
        X = np.asarray(X_normal, dtype=np.float32)
        if X.shape[1] != self.in_dim:
            raise ValueError(f"Expected {self.in_dim} features, got {X.shape[1]}.")

        model = _AEModule(self.in_dim, self.hidden_dim, self.latent_dim)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        x_tensor = torch.from_numpy(X)
        model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            recon = model(x_tensor)
            loss = loss_fn(recon, x_tensor)
            loss.backward()
            opt.step()

        model.eval()
        self.model_ = model

        # Post-training static INT8 calibration on normal training data
        with torch.no_grad():
            _, acts = model.forward_with_acts(x_tensor)
        act_arrays = [a.numpy() for a in acts]
        qparams = [_calc_affine_qparams(a) for a in act_arrays]

        self.in_scale_, self.in_zp_ = qparams[0]
        self.out_scale_, self.out_zp_ = qparams[-1]

        linear_layers = [model.fc1, model.fc2, model.fc3, model.fc4]
        relus = [True, True, True, False]
        self.q_layers_ = []

        for idx, (layer, use_relu) in enumerate(zip(linear_layers, relus)):
            w_fp = layer.weight.detach().numpy()
            b_fp = layer.bias.detach().numpy()

            max_w = float(np.max(np.abs(w_fp)))
            w_scale = max(max_w / 127.0, 1e-7)
            w_int8 = np.clip(np.round(w_fp / w_scale), -127, 127).astype(np.int8)

            in_scale, in_zp = qparams[idx]
            out_scale, out_zp = qparams[idx + 1]
            b_int32 = np.round(b_fp / (in_scale * w_scale)).astype(np.int32)

            self.q_layers_.append(
                QuantizedLayer(
                    w_int8=w_int8,
                    b_int32=b_int32,
                    w_scale=w_scale,
                    in_scale=in_scale,
                    in_zp=in_zp,
                    out_scale=out_scale,
                    out_zp=out_zp,
                    relu=use_relu,
                )
            )

        # Calibrate anomaly threshold using actual INT8 inference on normal data
        scores = self.score_samples(X)
        self.threshold_ = float(np.quantile(scores, self.quantile))
        return self

    def reconstruct_int8(self, X: np.ndarray) -> np.ndarray:
        """Run pure INT8 integer-arithmetic forward pass and dequantize output."""
        if not self.q_layers_:
            raise RuntimeError("INT8Autoencoder must be fitted before inference.")

        x_fp = np.asarray(X, dtype=np.float32)
        q = _quantize_affine(x_fp, self.in_scale_, self.in_zp_)

        for ql in self.q_layers_:
            # Integer matrix multiply: (q - in_zp) @ w_int8^T + b_int32
            q_centered = q.astype(np.int32) - ql.in_zp
            acc = q_centered @ ql.w_int8.astype(np.int32).T + ql.b_int32
            # Requantize to next layer's INT8 scale
            mult = (ql.in_scale * ql.w_scale) / ql.out_scale
            q_next = np.round(acc.astype(np.float64) * mult) + ql.out_zp
            if ql.relu:
                q_next = np.maximum(q_next, ql.out_zp)
            q = np.clip(q_next, -128, 127).astype(np.int8)

        return (q.astype(np.float32) - self.out_zp_) * self.out_scale_

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        recon = self.reconstruct_int8(X)
        diff = np.asarray(X, dtype=np.float32) - recon
        return np.mean(diff * diff, axis=1).astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.score_samples(X) > self.threshold_).astype(np.int64)

    def ram_bytes(self) -> int:
        """Peak activation tensor arena for batch=1 INT8 inference."""
        # Two ping-pong activation buffers of max layer width (16 bytes) + int32 accumulator (16*4)
        max_w = max(self.in_dim, self.hidden_dim)
        return int(2 * max_w + max_w * 4 + 256)  # +256B TFLite Micro interpreter scratch
