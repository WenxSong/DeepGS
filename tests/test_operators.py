"""Operator prediction, training isolation and checkpoints; short runs without accuracy claims."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from soilwadi.coefficients import NetworkCoefficient
from soilwadi.contracts import SelectionResult
from soilwadi.experiment import NetworkConfig
from soilwadi.fixed_inversion import equation_residual
from soilwadi.operator_training import (OperatorSettings, interval_samples, load_operator, predict_scenarios,
                                      save_operator, train_operator)
from soilwadi.operators import MultiInputOperator, rollout
from soilwadi.scenarios import ScenarioSet

DEPTHS = [0.1, 0.3]
FAST = OperatorSettings(width=16, rank=16, hidden_layers=2, steps=40, check_every=10, data_points=128, collocation_points=64)
EQUATION = SelectionResult.supplied(("theta_z", "theta_zz", "theta_z^2"))
DEPTH_EQUATION = SelectionResult.supplied(("1", "theta_z", "theta_zz", "theta_z^2"))


def scenario_set(n=6):
    rng = np.random.default_rng(3)
    times, depths = np.linspace(0, 3, 31), np.linspace(0, 0.5, 11)
    rain = rng.uniform(0, 0.03, (n, 3))
    wetness = np.concatenate((np.zeros((n, 1)), np.cumsum(rain, axis=1)), axis=1)
    stored = np.stack([np.interp(times, np.arange(4), w) for w in wetness])
    theta = 0.2 + stored[:, :, None] * np.exp(-3 * depths)[None, None]
    split = np.array(["train"] * (n - 2) + ["validation", "test"])
    return ScenarioSet(np.array([f"s{i}" for i in range(n)]), split, times, depths, theta, np.arange(4.0), rain,
                       np.full((n, 3), 0.002))


def small_operator():
    torch.manual_seed(0)
    return MultiInputOperator(DEPTHS, 1.0, ([0, 0], [0.03, 0.01]), (0.0, 0.5), (0.15, 0.35), width=16, hidden_layers=2, rank=8)


def test_intervals_keep_every_observation_and_start_from_the_first():
    scenarios = scenario_set()
    samples = interval_samples(scenarios, ["s0", "s2"], DEPTHS)
    assert samples.forcing.shape == (6, 2) and samples.initial.shape == (6, 2)
    assert len(samples.theta) == 2 * 3 * 11 * 2  # both ends of every interval belong to it
    assert np.array_equal(samples.initial[4], scenarios.theta[2, 10, [2, 6]])
    assert samples.forcing[4].tolist() == [scenarios.precipitation[2, 1], 0.002]
    start = samples.t == 0
    expected = samples.initial[samples.row[start], (samples.z[start] > 0.2).astype(int)]
    assert np.array_equal(samples.theta[start], expected)


def test_prediction_is_continuous_across_intervals_and_bounded():
    operator, scenarios = small_operator(), scenario_set()
    out = predict_scenarios(operator, scenarios, ["s0", "s1"], [0.0, 0.1, 0.2, 0.5])
    assert out.shape == (2, 31, 4)
    assert out.min() >= 0.15 and out.max() <= 0.35
    first = rollout(operator, scenarios.theta[:1, 0][:, [2, 6]], np.zeros((1, 1, 2)), [0.0, 1.0], [1.0], DEPTHS)[:, 0]
    both = rollout(operator, scenarios.theta[:1, 0][:, [2, 6]], np.zeros((1, 2, 2)), [0.0, 1.0, 2.0], [1.5], DEPTHS)
    again = rollout(operator, first, np.zeros((1, 1, 2)), [0.0, 1.0], [0.5], DEPTHS)
    assert np.allclose(both, again, atol=1e-6)


def test_later_rain_cannot_change_earlier_predictions():
    operator, scenarios = small_operator(), scenario_set()
    initial = scenarios.theta[:1, 0][:, [2, 6]]
    dry, wet = np.zeros((1, 3, 2)), np.zeros((1, 3, 2))
    wet[0, 2, 0] = 0.03
    a, b = (rollout(operator, initial, f, np.arange(4.0), scenarios.times, DEPTHS) for f in (dry, wet))
    until = scenarios.times <= 2 + 1e-9
    assert np.array_equal(a[:, until], b[:, until])
    assert not np.allclose(a[:, ~until], b[:, ~until])


@pytest.mark.parametrize("change", [dict(depths=[0.6]), dict(times=[4.0]), dict(forcing_edges=[0.0, 0.5]),
                                    dict(initial=np.zeros((1, 3))), dict(forcing=np.full((1, 1, 2), np.nan))])
def test_queries_outside_the_trained_problem_are_rejected(change):
    query = dict(initial=np.full((1, 2), 0.2), forcing=np.zeros((1, 1, 2)), forcing_edges=[0.0, 1.0], times=[0.5], depths=[0.2])
    rollout(small_operator(), **query)
    with pytest.raises(ValueError):
        rollout(small_operator(), **{**query, **change})


def test_shared_residual_vanishes_for_an_exact_solution():
    """theta = 0.25 + a exp(-D k^2 t) cos(kz) solves theta_t = D theta_zz."""
    D, k = 0.02, 5.0
    field = lambda z, t: 0.25 + 0.05 * torch.exp(-D * k**2 * t) * torch.cos(k * z)
    z, t = (torch.rand(50, 1, dtype=torch.float64).requires_grad_(True) for _ in range(2))
    residual = equation_residual(field, lambda theta, z: torch.full_like(theta, D), ("theta_zz",), z, t)
    assert residual.abs().max() < 1e-12


@pytest.mark.parametrize("constraint", [None, EQUATION])
def test_training_ignores_test_scenarios_and_is_repeatable(constraint):
    scenarios = scenario_set()
    altered = scenarios.theta.copy()
    altered[-1] = 0.3
    runs = [train_operator(s, DEPTHS, constraint, FAST, 0.03) for s in (scenarios, replace(scenarios, theta=altered))]
    for a, b in zip(runs[0].operator.state_dict().values(), runs[1].operator.state_dict().values()):
        assert torch.equal(a, b)
    assert runs[0].history == runs[1].history
    assert runs[0].terms == (() if constraint is None else EQUATION.terms)
    assert (runs[0].coefficients is None) == (constraint is None)


def test_kept_model_has_the_lowest_validation_error():
    scenarios = scenario_set()
    result = train_operator(scenarios, DEPTHS, None, FAST)
    truth = scenarios.observations("s4").select_depths(DEPTHS).theta
    error = np.sqrt(np.mean((predict_scenarios(result.operator, scenarios, ["s4"], DEPTHS)[0] - truth) ** 2))
    assert error == pytest.approx(min(h["validation_rmse"] for h in result.history), rel=1e-5)
    assert result.metadata["validation"] == ["s4"] and "s5" not in result.metadata["train"]


def test_constraint_changes_training_but_not_the_starting_point():
    scenarios = scenario_set()
    first = replace(FAST, steps=1, check_every=1, learning_rate=1e-12)
    free, constrained = (train_operator(scenarios, DEPTHS, c, first) for c in (None, EQUATION))
    for a, b in zip(free.operator.parameters(), constrained.operator.parameters()):
        assert torch.allclose(a, b, atol=1e-9)
    assert free.history[0]["data_loss"] == constrained.history[0]["data_loss"]
    free, constrained = (train_operator(scenarios, DEPTHS, c, FAST) for c in (None, EQUATION))
    assert not torch.equal(free.operator.bias, constrained.operator.bias)


@pytest.mark.parametrize("constraint, soil", [(None, "homogeneous"), (EQUATION, "homogeneous"), (DEPTH_EQUATION, "heterogeneous")])
def test_checkpoint_round_trip(tmp_path, constraint, soil):
    scenarios = scenario_set()
    result = train_operator(scenarios, DEPTHS, constraint, FAST, 0.03, soil)
    save_operator(tmp_path / "operator.pt", result)
    loaded = load_operator(tmp_path / "operator.pt")
    a, b = (predict_scenarios(r.operator, scenarios, ["s5"], [0.05, 0.2]) for r in (result, loaded))
    assert np.array_equal(a, b)
    assert loaded.terms == result.terms and loaded.metadata["constraint"] == ("none" if constraint is None else "supplied")
    if constraint is not None:
        theta, z = torch.full((1, 1), 0.22), torch.full((1, 1), 0.3)
        assert torch.equal(result.coefficients(theta, z), loaded.coefficients(theta, z))
        assert loaded.coefficients.spec == result.coefficients.spec
    torch.save(dict(format_version=1, kind="other"), tmp_path / "other.pt")
    with pytest.raises(ValueError, match="checkpoint"):
        load_operator(tmp_path / "other.pt")


def test_heterogeneous_constraint_uses_interacting_scaled_coefficients():
    result = train_operator(scenario_set(), DEPTHS, DEPTH_EQUATION, FAST, 0.03, "heterogeneous")
    spec = result.coefficients.spec
    assert (spec["soil"], spec["settings"]["architecture"], spec["depth_bounds"]) == ("heterogeneous", "fusion", [0.0, 0.5])
    theta, z = torch.full((2, 1), 0.22), torch.tensor([[0.1], [0.4]])
    shallow, deep = result.coefficients(theta, z)
    assert not torch.allclose(shallow, deep)
    additive = train_operator(scenario_set(), DEPTHS, DEPTH_EQUATION, replace(FAST, network=NetworkConfig()), 0.03, "heterogeneous")
    assert additive.coefficients.spec["settings"]["architecture"] == "additive"


def test_input_scaling_is_opt_in_and_only_for_depth_dependent_coefficients():
    bounds, settings = (0.1, 0.4), NetworkConfig(architecture="fusion")
    build = lambda depth_bounds: (torch.manual_seed(0), NetworkCoefficient(("theta_z",), "heterogeneous", bounds, settings, depth_bounds))[1]
    plain, scaled = build(None), build((0.0, 0.5))
    assert "depth_bounds" not in plain.spec  # checkpoints written before the option stay readable
    theta, z = torch.tensor([[0.25]]), torch.tensor([[0.375]])
    assert torch.allclose(scaled(theta, z), plain.branches[0](torch.zeros(1, 1), torch.full((1, 1), 0.5)), atol=1e-6)
    for soil, depth_bounds in (("homogeneous", (0.0, 0.5)), ("heterogeneous", (0.5, 0.5))):
        with pytest.raises(ValueError, match="depth_bounds"):
            NetworkCoefficient(("theta_z",), soil, bounds, settings, depth_bounds)


def test_unusable_training_requests_are_rejected():
    scenarios = scenario_set()
    no_validation = replace(scenarios, split=np.array(["train"] * 5 + ["test"]))
    for arguments in ((no_validation, DEPTHS, None, FAST), (scenarios, [0.12], None, FAST), (scenarios, [0.3, 0.1], None, FAST),
                      (scenarios, DEPTHS, SelectionResult.supplied(()), FAST), (scenarios, DEPTHS, None, FAST, 0.5)):
        with pytest.raises(ValueError):
            train_operator(*arguments)
    with pytest.raises(ValueError):
        OperatorSettings(steps=0)
