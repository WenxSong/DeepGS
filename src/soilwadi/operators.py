"""Multi-input operator for one soil column, advanced one forcing interval at a time.

The operator maps the forcing of an interval and the water content at the sensor depths when the
interval starts to theta(z, t) inside that interval. Longer predictions feed the state predicted
at the end of one interval into the next, so later forcing can never affect earlier times.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .networks import ACTIVATIONS


class _Subnetwork(nn.Module):
    """Fully connected network with inputs scaled to [-1, 1] from fixed bounds."""

    def __init__(self, bounds, width: int, hidden_layers: int, rank: int, activation: str):
        super().__init__()
        lower, upper = (torch.as_tensor(np.asarray(b, dtype=np.float64)) for b in bounds)
        self.register_buffer("lower", lower.to(torch.get_default_dtype()))
        self.register_buffer("span", (upper - lower).clamp(min=1e-6).to(torch.get_default_dtype()))
        widths = [lower.numel(), *[width] * hidden_layers]
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths[:-1], widths[1:]))
        self.output = nn.Linear(width, rank)
        self.activation = ACTIVATIONS[activation]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = 2 * (x - self.lower) / self.span - 1
        for layer in self.hidden:
            x = self.activation(layer(x))
        return self.output(x)


class MultiInputOperator(nn.Module):
    """Two input networks (forcing, initial state) combined with one for the query position."""

    def __init__(self, sensor_depths: Sequence[float], duration: float, forcing_bounds, depth_bounds, theta_bounds,
                 width: int = 64, hidden_layers: int = 3, rank: int = 64, activation: str = "silu"):
        super().__init__()
        self._spec = dict(sensor_depths=[float(d) for d in sensor_depths], duration=float(duration),
                          forcing_bounds=[[float(v) for v in b] for b in forcing_bounds],
                          depth_bounds=[float(v) for v in depth_bounds], theta_bounds=[float(v) for v in theta_bounds],
                          width=width, hidden_layers=hidden_layers, rank=rank, activation=activation)
        low, high = self._spec["theta_bounds"]
        n = len(self._spec["sensor_depths"])
        shared = (width, hidden_layers, rank, activation)
        self.forcing = _Subnetwork(self._spec["forcing_bounds"], *shared)
        self.initial = _Subnetwork(([low] * n, [high] * n), *shared)
        z_low, z_high = self._spec["depth_bounds"]
        self.position = _Subnetwork(([z_low, 0.0], [z_high, duration]), *shared)
        self.bias = nn.Parameter(torch.zeros(1))

    @property
    def spec(self) -> dict:
        return deepcopy(self._spec)

    def forward(self, forcing: torch.Tensor, initial: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """One row per query; t is measured from the start of the interval."""
        product = self.forcing(forcing) * self.initial(initial) * self.position(torch.cat([z, t], dim=1))
        value = product.sum(dim=1, keepdim=True) + self.bias
        low, high = value.new_tensor(self._spec["theta_bounds"]).unbind()
        return torch.lerp(low, high, torch.sigmoid(value))


def _query(model, forcing, initial, depths, offsets):
    """Predict (n_scenarios, n_offsets, n_depths) for one interval."""
    n, nt, nz = len(forcing), len(offsets), len(depths)
    expand = lambda x: x[:, None, :].expand(n, nt * nz, x.shape[1]).reshape(n * nt * nz, x.shape[1])
    z = depths.repeat(n * nt)[:, None]
    t = offsets.repeat_interleave(nz).repeat(n)[:, None]
    return model(expand(forcing), expand(initial), z, t).reshape(n, nt, nz)


def rollout(model: MultiInputOperator, initial: np.ndarray, forcing: np.ndarray, forcing_edges: np.ndarray,
            times: np.ndarray, depths: Sequence[float]) -> np.ndarray:
    """Continuous prediction from the first state only; returns (n_scenarios, n_times, n_depths).

    initial has one row per scenario and one column per sensor depth. forcing has shape
    (n_scenarios, n_intervals, 2) holding precipitation and evaporation in m/day.
    """
    spec = model.spec
    initial, forcing = np.asarray(initial, dtype=float), np.asarray(forcing, dtype=float)
    edges, times, depths = (np.asarray(v, dtype=float) for v in (forcing_edges, times, depths))
    if initial.ndim != 2 or initial.shape[1] != len(spec["sensor_depths"]) or not np.isfinite(initial).all():
        raise ValueError("initial must be finite with one column per sensor depth")
    if forcing.shape != (len(initial), edges.size - 1, 2) or not np.isfinite(forcing).all():
        raise ValueError("forcing must be finite with shape (n_scenarios, n_intervals, 2)")
    if not np.allclose(np.diff(edges), spec["duration"]):
        raise ValueError(f"The operator was trained for forcing intervals of {spec['duration']} days")
    if times.size == 0 or times.min() < edges[0] - 1e-9 or times.max() > edges[-1] + 1e-9:
        raise ValueError("Prediction times must lie within the forcing record")
    low, high = spec["depth_bounds"]
    if depths.size == 0 or depths.min() < low - 1e-9 or depths.max() > high + 1e-9:
        raise ValueError(f"Prediction depths must lie within the trained range {low} to {high} m")
    parameter = next(model.parameters())
    tensor = lambda x: torch.as_tensor(x, dtype=parameter.dtype, device=parameter.device)
    interval = np.clip(np.searchsorted(edges, times - 1e-9, side="left") - 1, 0, edges.size - 2)
    sensors, state = tensor(spec["sensor_depths"]), tensor(initial)
    out = np.empty((len(initial), times.size, depths.size))
    with torch.no_grad():
        for k in range(edges.size - 1):
            rates = tensor(forcing[:, k])
            rows = np.flatnonzero(interval == k)
            if rows.size:
                out[:, rows] = _query(model, rates, state, tensor(depths), tensor(times[rows] - edges[k])).cpu().numpy()
            state = _query(model, rates, state, sensors, tensor([spec["duration"]]))[:, 0]
    return out
