"""Train an operator on many scenarios of one column, optionally constrained by a frozen equation.

Training scenarios provide the data and the constraint. Validation scenarios only choose which
state of the run is kept, by continuous prediction at the observed depths. Test scenarios are
never read here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .coefficients import NetworkCoefficient, coefficient_from_spec
from .contracts import CANONICAL_UNITS, OperatorResult, SelectionResult
from .experiment import NetworkConfig, OperatorSettings
from .fixed_inversion import _rng, equation_residual
from .operators import MultiInputOperator, rollout
from .scenarios import ScenarioSet


@dataclass(frozen=True)
class IntervalSamples:
    """Observations regrouped by forcing interval; row points into forcing and initial."""

    forcing: np.ndarray  # (n_intervals, 2) precipitation and evaporation, m/day
    initial: np.ndarray  # (n_intervals, n_sensors)
    row: np.ndarray
    z: np.ndarray
    t: np.ndarray  # days since the interval started
    theta: np.ndarray


def _coefficient_model(terms, soil, theta_bounds, depth_bounds, settings: OperatorSettings) -> NetworkCoefficient:
    """Conductivity scaled with depth multiplies every coefficient, which additive networks cannot express."""
    heterogeneous = soil == "heterogeneous"
    network = settings.network or NetworkConfig(architecture="fusion" if heterogeneous else "additive")
    return NetworkCoefficient(terms, soil, theta_bounds, network, depth_bounds if heterogeneous else None)


def _sensor_columns(scenarios: ScenarioSet, depths: Sequence[float]) -> np.ndarray:
    depths = np.asarray(depths, dtype=float)
    distance = np.abs(scenarios.depths[None, :] - depths[:, None])
    if depths.size == 0 or (np.diff(depths) <= 0).any() or distance.min(axis=1).max() > 5e-4:
        raise ValueError("Operator depths must be strictly increasing observed depths")
    return distance.argmin(axis=1)


def forcing_of(scenarios: ScenarioSet, ids: Sequence[str]) -> np.ndarray:
    rows = [scenarios.index(i) for i in ids]
    return np.stack((scenarios.precipitation[rows], scenarios.evaporation[rows]), axis=2)


def interval_samples(scenarios: ScenarioSet, ids: Sequence[str], depths: Sequence[float]) -> IntervalSamples:
    """Every interval of every scenario, with its first observation as the initial state."""
    rows, columns = [scenarios.index(i) for i in ids], _sensor_columns(scenarios, depths)
    theta, edges, times = scenarios.theta[rows][:, :, columns], scenarios.forcing_edges, scenarios.times
    z = scenarios.depths[columns]
    parts, initial = [], []
    n, m = len(rows), len(edges) - 1
    for k in range(m):
        inside = np.flatnonzero((times >= edges[k] - 1e-9) & (times <= edges[k + 1] + 1e-9))
        initial.append(theta[:, inside[0]])
        block = theta[:, inside]
        shape = block.shape
        parts.append((np.broadcast_to((np.arange(n) * m + k)[:, None, None], shape).ravel(),
                      np.broadcast_to(z, shape).ravel(),
                      np.broadcast_to((times[inside] - edges[k])[None, :, None], shape).ravel(), block.ravel()))
    row, zs, ts, values = (np.concatenate(column) for column in zip(*parts))
    return IntervalSamples(forcing_of(scenarios, ids).reshape(n * m, 2), np.stack(initial, axis=1).reshape(n * m, -1),
                           row, zs, ts, values)


def _rate_scale(scenarios: ScenarioSet, ids, columns) -> float:
    """Typical size of theta_t at the observed depths, which makes the residual dimensionless."""
    theta = scenarios.theta[[scenarios.index(i) for i in ids]][:, :, columns]
    rate = np.diff(theta, axis=1) / np.diff(scenarios.times)[None, :, None]
    return max(float(np.sqrt(np.mean(rate**2))), 1e-12)


def predict_scenarios(operator: MultiInputOperator, scenarios: ScenarioSet, ids: Sequence[str],
                      depths: Sequence[float]) -> np.ndarray:
    """Continuous prediction from each scenario's first observation at the sensor depths."""
    rows = [scenarios.index(i) for i in ids]
    columns = _sensor_columns(scenarios, operator.spec["sensor_depths"])
    first = int(np.argmin(np.abs(scenarios.times - scenarios.forcing_edges[0])))
    return rollout(operator, scenarios.theta[rows, first][:, columns], forcing_of(scenarios, ids),
                   scenarios.forcing_edges, scenarios.times, depths)


def train_operator(scenarios: ScenarioSet, depths: Sequence[float], constraint: SelectionResult | None,
                   settings: OperatorSettings, evaporation_depth: float = 0.0, soil: str = "homogeneous",
                   device="cpu", verbose: bool = False) -> OperatorResult:
    """constraint is a frozen structure, or None to learn from the data alone.

    The initial operator and the data batches depend on the seed only, so runs that differ in
    their constraint are directly comparable.
    """
    terms = () if constraint is None else tuple(constraint.terms)
    if constraint is not None:
        constraint.assert_unchanged()
        if not terms:
            raise ValueError("The constraint has no terms; pass None to train without an equation")
    train, validation = sorted(scenarios.ids("train")), sorted(scenarios.ids("validation"))
    if not train or not validation:
        raise ValueError("Operator training needs training and validation scenarios")
    depths = [float(d) for d in depths]
    columns = _sensor_columns(scenarios, depths)
    bottom = float(scenarios.depths[-1])
    if not 0 <= evaporation_depth < bottom:
        raise ValueError("evaporation_depth must lie inside the column")
    samples = interval_samples(scenarios, train, depths)
    device = torch.device(device)
    dtype = torch.float32
    theta_bounds = (float(samples.theta.min()) - settings.margin, float(samples.theta.max()) + settings.margin)
    edges = scenarios.forcing_edges
    with _rng(settings.seed, device):
        operator = MultiInputOperator(depths, edges[1] - edges[0], (samples.forcing.min(axis=0), samples.forcing.max(axis=0)),
                                      (float(scenarios.depths[0]), bottom), theta_bounds, settings.width, settings.hidden_layers,
                                      settings.rank, settings.activation).to(device=device, dtype=dtype)
    coefficients = None
    if terms:
        with _rng(settings.seed + 1000003, device):
            coefficients = _coefficient_model(terms, soil, theta_bounds, (float(scenarios.depths[0]), bottom), settings
                                              ).to(device=device, dtype=dtype)
    parameters = [*operator.parameters(), *(coefficients.parameters() if terms else ())]
    optimizer = torch.optim.Adam(parameters, lr=settings.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings.steps)
    batches, collocation = (torch.Generator(device=device).manual_seed(settings.seed + k) for k in (29, 97))

    tensor = lambda x: torch.as_tensor(x, dtype=dtype, device=device)
    forcing, initial = tensor(samples.forcing), tensor(samples.initial)
    row = torch.as_tensor(samples.row, device=device)
    z, t, theta = (tensor(v)[:, None] for v in (samples.z, samples.t, samples.theta))
    variance, rate = float(np.var(samples.theta)), _rate_scale(scenarios, train, columns)
    observed = scenarios.theta[[scenarios.index(i) for i in validation]][:, :, columns]

    best, best_error, history = None, np.inf, []
    for step in range(1, settings.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        pick = torch.randint(len(row), (settings.data_points,), generator=batches, device=device)
        inputs = row[pick]
        data_loss = (operator(forcing[inputs], initial[inputs], z[pick], t[pick]) - theta[pick]).square().mean() / variance
        loss, pde_loss = data_loss, None
        if terms:
            n = settings.collocation_points
            chosen = torch.randint(len(forcing), (n,), generator=collocation, device=device)
            unit = torch.rand((n, 2), generator=collocation, device=device, dtype=dtype)
            z_r = (evaporation_depth + (bottom - evaporation_depth) * unit[:, :1]).requires_grad_(True)
            t_r = (unit[:, 1:] * operator.spec["duration"]).requires_grad_(True)
            profile = lambda zq, tq: operator(forcing[chosen], initial[chosen], zq, tq)
            pde_loss = (equation_residual(profile, coefficients, terms, z_r, t_r) / rate).square().mean()
            loss = loss + settings.pde_weight * pde_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite operator loss at step {step}")
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % settings.check_every == 0 or step == settings.steps:
            error = float(np.sqrt(np.mean((predict_scenarios(operator, scenarios, validation, depths) - observed) ** 2)))
            history.append(dict(step=step, data_loss=float(data_loss.detach()),
                                pde_loss=None if pde_loss is None else float(pde_loss.detach()), validation_rmse=error))
            if verbose:
                print(history[-1], flush=True)
            if error < best_error:
                best_error = error
                best = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in (operator, coefficients) if m is not None]
    if best is None:
        raise RuntimeError("Operator training never produced a finite validation error")
    for model, state in zip((m for m in (operator, coefficients) if m is not None), best):
        model.load_state_dict(state)
        model.eval()
    if constraint is not None:
        constraint.assert_unchanged()
    source = "none" if constraint is None else "supplied" if constraint.library_fingerprint.startswith("supplied:") else "selected"
    metadata = dict(settings=asdict(settings), soil=soil, evaporation_depth=float(evaporation_depth), constraint=source,
                    structure_fingerprint=None if constraint is None else constraint.library_fingerprint,
                    train=train, validation=validation, rate_scale=rate, validation_rmse=best_error,
                    kept_step=min(history, key=lambda h: h["validation_rmse"])["step"])
    return OperatorResult(terms=terms, operator=operator, coefficients=coefficients, history=tuple(history), metadata=metadata)


def save_operator(path: str | Path, result: OperatorResult) -> None:
    """Tensor-only checkpoint that states which column depths and interval length it serves."""
    torch.save(dict(format_version=1, kind="operator", units=dict(CANONICAL_UNITS), terms=list(result.terms),
                    operator_spec=result.operator.spec, operator_state=result.operator.state_dict(),
                    coefficient_spec=None if result.coefficients is None else result.coefficients.spec,
                    coefficient_state=None if result.coefficients is None else result.coefficients.state_dict(),
                    history=list(result.history), metadata=result.metadata), path)


def load_operator(path: str | Path, device="cpu") -> OperatorResult:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("kind") != "operator":
        raise ValueError("Unsupported operator checkpoint format")
    operator = MultiInputOperator(**checkpoint["operator_spec"]).to(device=device, dtype=torch.float32)
    operator.load_state_dict(checkpoint["operator_state"], strict=True)
    coefficients = None
    if checkpoint["coefficient_spec"] is not None:
        coefficients = coefficient_from_spec(checkpoint["coefficient_spec"]).to(device=device, dtype=torch.float32)
        coefficients.load_state_dict(checkpoint["coefficient_state"], strict=True)
        coefficients.eval()
    operator.eval()
    return OperatorResult(terms=tuple(checkpoint["terms"]), operator=operator, coefficients=coefficients,
                          history=tuple(checkpoint["history"]), metadata=checkpoint["metadata"])
