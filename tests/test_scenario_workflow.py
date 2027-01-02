"""From a scenario file to a saved operator and predictions; short runs without accuracy claims."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import soilwadi
from soilwadi.cli import main
from soilwadi.experiment import load_experiment
from test_operators import scenario_set

ROOT = Path(__file__).resolve().parents[1]
TRAINING = dict(width=8, rank=8, hidden_layers=1, steps=6, check_every=3, data_points=32, collocation_points=16)
THREE_TERMS = ["theta_z", "theta_zz", "theta_z^2"]


def write_scenarios(folder, **changes):
    values = {k: v for k, v in vars(scenario_set()).items()} | changes
    np.savez(folder / "scenarios.npz", **values)
    return folder / "scenarios.npz"


def experiment(folder, operator=None, **extra):
    raw = dict(schema_version=2, problem=dict(soil="homogeneous"),
               data=dict(path=str(write_scenarios(folder)), format="scenarios", depths=[0.1, 0.3]),
               preprocess=dict(differentiation="fd"),
               structure=dict(selector="group", grouping=dict(min_group_size=20, win_size=0.02)),
               inversion=dict(enabled=False),
               operator=dict(enabled=True, constraint="supplied", terms=THREE_TERMS, evaporation_depth=0.03, training=TRAINING))
    raw["operator"].update(operator or {})
    for section, values in extra.items():
        raw.setdefault(section, {}).update(values)
    return raw


def trained(tmp_path, **operator):
    result = soilwadi.run(experiment(tmp_path, operator), device="cpu", output=tmp_path / "run")
    return result, tmp_path / "run" / "operator" / "model.pt"


def test_supplied_equation_trains_saves_and_reloads(tmp_path):
    result, model = trained(tmp_path)
    assert result.execution_status == "completed" and result.operator.terms == tuple(THREE_TERMS)
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["structure_source"] == "supplied" and summary["operator"]["status"] == "completed"
    assert summary["scenarios"]["test"] == ["s5"] and "rmse" not in json.dumps(summary["scenarios"])
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["stages"] == dict(selection="not_requested", operator="completed")
    scenarios = scenario_set()
    direct = soilwadi.predict(model, tmp_path / "scenarios.npz", [0.1, 0.3], "test")
    assert direct["scenario_ids"].tolist() == ["s5"] and direct["theta"].shape == (1, scenarios.times.size, 2)
    expected = np.sqrt(np.mean((direct["theta"][0, 1:, 0] - scenarios.theta[5, 1:, 2]) ** 2))
    assert direct["rmse"]["0.1"] == pytest.approx(expected)


def test_selection_runs_once_on_training_scenarios_and_constrains_the_operator(tmp_path):
    result, _ = trained(tmp_path, constraint="selected", terms=None)
    assert result.selection.status == "selected" and result.operator.terms == result.selection.terms
    coverage = json.loads((tmp_path / "run" / "selection" / "coverage.json").read_text())
    assert coverage  # which water contents and scenarios support the selected structure
    held_out = scenario_set().theta.copy()
    held_out[4:] = 0.31
    raw = experiment(tmp_path, dict(enabled=False, constraint="selected", terms=None))
    raw["data"]["path"] = str(write_scenarios(tmp_path, theta=held_out))
    again = soilwadi.run(raw, device="cpu", output=tmp_path / "again")
    assert again.selection.library_fingerprint == result.selection.library_fingerprint and again.operator is None


def test_unconstrained_operator_needs_no_structure(tmp_path):
    result, _ = trained(tmp_path, constraint="none", terms=None)
    assert result.selection is None and result.operator.terms == () and result.operator.coefficients is None


def test_empty_selection_stops_before_training(tmp_path, monkeypatch):
    from soilwadi.contracts import SelectionResult
    monkeypatch.setattr("soilwadi.scenario_workflow.select",
                        lambda library, *_: SelectionResult("empty", (), (), None, ({"terms": ()},), library.fingerprint))
    monkeypatch.setattr("soilwadi.scenario_workflow.train_operator", lambda *a, **k: pytest.fail("trained without a structure"))
    result, _ = trained(tmp_path, constraint="selected", terms=None)
    assert result.operator is None
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["operator"]["status"] == "skipped_no_structure"


def test_failed_training_is_recorded(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("no memory")
    monkeypatch.setattr("soilwadi.scenario_workflow.train_operator", fail)
    with pytest.raises(RuntimeError, match="no memory"):
        trained(tmp_path)
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["stages"]["operator"] == "failed"


def test_evaporation_depth_comes_from_the_configuration_or_the_metadata(tmp_path):
    with pytest.raises(ValueError, match="evaporation_depth"):
        trained(tmp_path, evaporation_depth=None)
    assert not (tmp_path / "run").exists()
    metadata = yaml.safe_load((ROOT / "data" / "synthetic" / "scenario_demo" / "metadata.yaml").read_text(encoding="utf-8"))
    (tmp_path / "metadata.yaml").write_text(yaml.safe_dump(metadata), encoding="utf-8")
    result, _ = trained(tmp_path, evaporation_depth=None)
    assert result.operator.metadata["evaporation_depth"] == 0.03


@pytest.mark.parametrize("extra,match", [
    (dict(inversion=dict(enabled=True)), "inversion.enabled: false"),
    (dict(preprocess=dict(differentiation="dnn"), operator=dict(constraint="selected", terms=None)), "differentiation: fd"),
    (dict(operator=dict(terms=None)), "operator.terms"),
    (dict(operator=dict(terms=["theta_q"])), "candidate term"),
    (dict(operator=dict(constraint="none")), "operator.terms"),
    (dict(operator=dict(training=dict(TRAINING, steps=0))), "steps"),
    (dict(data=dict(noise=0.01)), "noise"),
    (dict(identification=dict(scenarios=[])), "cannot be empty"),
])
def test_invalid_scenario_settings_fail_before_reading(tmp_path, extra, match):
    raw = experiment(tmp_path)
    for section, values in extra.items():
        raw.setdefault(section, {}).update(values)
    raw["data"]["path"] = str(tmp_path / "missing.npz")
    with pytest.raises(ValueError, match=match):
        load_experiment(raw)


def test_operator_settings_need_scenario_data():
    for section in (dict(operator=dict(enabled=True)), dict(identification=dict(depths=[0.1]))):
        with pytest.raises(ValueError, match="data.format: scenarios"):
            load_experiment(dict(schema_version=2, problem=dict(soil="homogeneous"), data=dict(path="x.npz", format="npz"),
                                 structure=dict(selector="group"), **section))


def test_predict_command_scores_scenarios_and_reads_forecasts(tmp_path, capsys):
    _, model = trained(tmp_path)
    scored = tmp_path / "scored.npz"
    main(["predict", str(model), str(tmp_path / "scenarios.npz"), "--split", "test", "--depths", "0.1", "0.2", "--output", str(scored)])
    assert "RMSE by depth" in capsys.readouterr().out
    scenarios = scenario_set()
    forecast = dict(initial=scenarios.theta[[5], 0][:, [2, 6]], forcing_edges=scenarios.forcing_edges, times=scenarios.times,
                    precipitation=scenarios.precipitation[[5]], evaporation=scenarios.evaporation[[5]])
    np.savez(tmp_path / "forecast.npz", **forecast)
    output = tmp_path / "forecast_result.npz"
    main(["predict", str(model), str(tmp_path / "forecast.npz"), "--depths", "0.1", "0.2", "--output", str(output)])
    assert "RMSE" not in capsys.readouterr().out
    with np.load(scored) as a, np.load(output) as b:
        assert np.array_equal(a["theta"], b["theta"]) and b["scenario_ids"].tolist() == ["forecast_0"]
    np.savez(tmp_path / "wet.npz", **{**forecast, "precipitation": np.full((1, 3), 0.2)})
    main(["predict", str(model), str(tmp_path / "wet.npz"), "--output", str(tmp_path / "wet_result.npz")])
    assert "100% of the forcing intervals lie outside the training range" in capsys.readouterr().out
    before = output.read_bytes()
    with pytest.raises(SystemExit):  # never overwrites a result
        main(["predict", str(model), str(tmp_path / "forecast.npz"), "--output", str(output)])
    np.savez(tmp_path / "incomplete.npz", initial=forecast["initial"])
    with pytest.raises(SystemExit):
        main(["predict", str(model), str(tmp_path / "incomplete.npz"), "--output", str(tmp_path / "other.npz")])
    assert output.read_bytes() == before and not (tmp_path / "other.npz").exists()


def test_bundled_scenarios_match_their_generator_and_configuration():
    spec = importlib.util.spec_from_file_location("make_scenario_demo", ROOT / "examples" / "make_scenario_demo.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    config = load_experiment(ROOT / "configs" / "operator_demo.yaml")
    with np.load(config.data.path) as saved:
        assert saved["theta"].shape == (16, 61, 26) and set(config.data.depths) <= set(saved["depths"])
        z = np.round(np.arange(51) * 0.01, 10)
        rain, evaporation = saved["precipitation"][3, :1], saved["evaporation"][3, :1]
        start = np.interp(z, saved["depths"], saved["theta"][3, 0])  # the initial profile is linear
        again = generator.simulate(generator.saturated_conductivity("homogeneous", z), z, start, rain, evaporation, 25)
        assert np.allclose(again[:, ::2], saved["theta"][3, :21], atol=1e-6)


@pytest.mark.parametrize("start", [0.12, 0.091])  # rain on dry soil, and on a surface dried out by evaporation
def test_generator_conserves_water(start):
    spec = importlib.util.spec_from_file_location("make_scenario_demo", ROOT / "examples" / "make_scenario_demo.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    z = np.round(np.arange(51) * 0.01, 10)
    ks = generator.saturated_conductivity("smooth", z)
    theta = generator.simulate(ks, z, np.full(51, start), np.array([0.02]), np.array([0.0]), 500)
    volume = np.full(51, 0.01)
    volume[[0, -1]] = 0.005
    drained = generator.conductivity(generator.pressure(theta[:, -1]), ks[-1]).mean()  # the bottom is still dry
    assert (volume * (theta[-1] - theta[0])).sum() == pytest.approx(0.02 - drained, abs=1e-6)
