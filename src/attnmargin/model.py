"""One-layer softmax attention with fixed head, trained by full-batch gradient descent."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from attnmargin.data import Array


@dataclass(frozen=True)
class TrainConfig:
    """Gradient descent settings. Snapshots of p = W z are stored at `snapshots` steps."""

    steps: int
    lr: float
    ridge: float = 0.0
    snapshots: tuple[int, ...] = ()
    trace_every: int = 0


@dataclass
class TrainResult:
    """Final p = W z, loss history at snapshots and stored snapshots."""

    p: Array
    losses: dict[int, float] = field(default_factory=dict)
    snapshots: dict[int, Array] = field(default_factory=dict)
    trace: list[float] = field(default_factory=list)


def attention_probs(X: Array, p: Array) -> Array:
    """softmax_t(x_it^T p) for each sample, shape (n, T)."""
    logits = X @ p
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return np.asarray(e / e.sum(axis=1, keepdims=True), dtype=np.float64)


def _loss(Xt: torch.Tensor, yt: torch.Tensor, vt: torch.Tensor, p: torch.Tensor,
          ridge: float) -> torch.Tensor:
    s = torch.softmax(Xt @ p, dim=1)
    f = (s * (Xt @ vt)).sum(dim=1)
    base = torch.nn.functional.softplus(-yt * f).mean()
    return base + 0.5 * ridge * (p @ p)


def train_gd(X: Array, y: Array, v: Array, cfg: TrainConfig, p0: Array | None = None,
             device: str = "cpu", dtype: torch.dtype = torch.float64) -> TrainResult:
    """GD on p = W z (z unit norm). Equivalent to GD on W by Lemma 1 of 2306.13596."""
    Xt = torch.from_numpy(X).to(device=device, dtype=dtype)
    yt = torch.from_numpy(y).to(device=device, dtype=dtype)
    vt = torch.from_numpy(v).to(device=device, dtype=dtype)
    p = torch.zeros(X.shape[2], dtype=dtype, device=device)
    if p0 is not None:
        p = torch.from_numpy(p0.copy()).to(device=device, dtype=dtype)
    p.requires_grad_(True)
    out = TrainResult(p=np.zeros(X.shape[2]))
    snaps = set(cfg.snapshots)
    for step in range(1, cfg.steps + 1):
        loss = _loss(Xt, yt, vt, p, cfg.ridge)
        (g,) = torch.autograd.grad(loss, p)
        with torch.no_grad():
            p -= cfg.lr * g
        if cfg.trace_every and step % cfg.trace_every == 0:
            out.trace.append(float(loss.item()))
        if step in snaps:
            out.snapshots[step] = p.detach().cpu().double().numpy().copy()
            out.losses[step] = float(loss.item())
    out.p = p.detach().cpu().double().numpy().copy()
    return out


def train_gd_full_w(X: Array, y: Array, v: Array, z: Array, steps: int, lr: float) -> Array:
    """GD on the full d x d matrix W with step lr/||z||^2 (Lemma 1 check). Returns W."""
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    vt = torch.from_numpy(v)
    zt = torch.from_numpy(z)
    W = torch.zeros(X.shape[2], X.shape[2], dtype=torch.float64, requires_grad=True)
    step_size = lr / float(zt @ zt)
    for _ in range(steps):
        s = torch.softmax(Xt @ (W @ zt), dim=1)
        f = (s * (Xt @ vt)).sum(dim=1)
        loss = torch.nn.functional.softplus(-yt * f).mean()
        (g,) = torch.autograd.grad(loss, W)
        with torch.no_grad():
            W -= step_size * g
    return W.detach().numpy().copy()
