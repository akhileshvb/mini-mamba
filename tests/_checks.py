"""Comparison helpers shared by golden tests."""

import math

import numpy as np
import torch

RESULTS: list[tuple[str, str, float, float]] = []


def _as_f64(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x) if not isinstance(x, torch.Tensor) else x).double()


def rel_rms(ours, gold) -> float:
    """||ours - gold||_2 / ||gold||_2."""
    a, b = _as_f64(ours), _as_f64(gold).reshape(_as_f64(ours).shape)
    return ((a - b).norm() / b.norm()).item()


def max_abs(ours, gold) -> float:
    a, b = _as_f64(ours), _as_f64(gold).reshape(_as_f64(ours).shape)
    return (a - b).abs().max().item()


def angle_rms(ours, gold) -> float:
    """RMS circular distance in radians (angle states may differ by multiples of 2π)."""
    a, b = _as_f64(ours), _as_f64(gold).reshape(_as_f64(ours).shape)
    d = torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi
    return d.square().mean().sqrt().item()


def unwrap_like(x, ref) -> torch.Tensor:
    """Shift x by the multiple of 2π that brings it closest to ref (element-wise)."""
    x, ref = _as_f64(x), _as_f64(ref).reshape(_as_f64(x).shape)
    return x - 2 * math.pi * torch.round((x - ref) / (2 * math.pi))


def check(name: str, metric: str, value: float, tol: float) -> None:
    RESULTS.append((name, metric, value, tol))
    assert value <= tol, f"{name}: {metric} = {value:.4e} > tol {tol:.4e}"


def info(name: str, metric: str, value: float) -> None:
    """Record a measured value that is reported but not asserted."""
    RESULTS.append((name, metric, value, float("nan")))
