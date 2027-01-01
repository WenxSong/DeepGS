"""Workflow for scenario data: pool and select once, then optionally train an operator.

Test scenarios are neither selected on, trained on nor scored here. Use the predict command on
them once all choices have been made.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .artifacts import finite_json, save_selection
from .contracts import CANONICAL_UNITS, InversionResult, RunResult, SelectionResult
from .operator_training import forcing_of, load_operator, save_operator, train_operator
from .operators import rollout
from .provenance import file_record
from .scenarios import coverage, load_scenarios, pool_scenarios
from .selection import select
from .utils import save_json

PREDICTION_ARRAYS = ("initial", "forcing_edges", "precipitation", "evaporation", "times")


def _load(config):
    """Read the scenarios, and the evaporating depth from the metadata unless it is configured."""
    from .workflow import _dataset_provenance
    record = file_record(config.data.path)
    report, metadata_record = _dataset_provenance(config)
    scenarios = load_scenarios(config.data.path)
    if file_record(config.data.path)["sha256"] != record["sha256"]:
        raise ValueError("Input file changed while loading")
    depth = config.operator.evaporation_depth
    if depth is None:
        if report is None:
            raise ValueError("Set operator.evaporation_depth, or describe the column in a metadata.yaml beside the scenario file")
        depth = report["column"]["evaporation_depth"]
    return scenarios, float(depth), [record] + ([metadata_record] if metadata_record else []), report


def _identify(config, scenarios, evaporation_depth):
    """Pool the training scenarios below the evaporating layer and select one structure."""
    options = config.identification
    depths = options.depths
    if depths is None:
        inner = scenarios.depths[2:-2]  # the stencils need two neighbours on each side
        depths = inner[inner > evaporation_depth + 1e-9].tolist()
    elif min(depths) <= evaporation_depth:
        raise ValueError(f"identification.depths must lie below the evaporating layer ({evaporation_depth} m)")
    pooled = pool_scenarios(scenarios, options.scenarios, depths, config.library.max_order, options.skip_after_forcing_change)
    return select(pooled, config.structure, config.problem.soil), pooled


def run_scenarios(source, config, device, folder: Path) -> RunResult:
    from .workflow import _equation_text, _save_config, _start_manifest, _utc_now
    scenarios, evaporation_depth, inputs, report = _load(config)
    settings = config.operator
    folder.mkdir(parents=True, exist_ok=True)
    _save_config(source, config, folder)
    manifest = _start_manifest(config, device, inputs, report)
    manifest.update(workflow="scenarios", stage_timings={},
                    stages=dict(selection="pending" if config.uses_selection else "not_requested",
                                operator="pending" if settings.enabled else "not_requested"))
    started, phase, selection, operator = time.monotonic(), "selection", None, None

    def stage(name, action):
        manifest["stages"][name] = "running"
        save_json(folder / "manifest.json", finite_json(manifest))
        begun = time.monotonic()
        value = action()
        manifest["stage_timings"][name] = dict(elapsed_seconds=time.monotonic() - begun)
        return value

    try:
        if config.uses_selection:
            selection, pooled = stage("selection", lambda: _identify(config, scenarios, evaporation_depth))
            manifest["stages"]["selection"] = selection.status
            manifest["library_fingerprint"] = selection.library_fingerprint
            save_selection(folder, selection, pooled, config.runtime.save_library)
            save_json(folder / "selection" / "coverage.json", finite_json(coverage(pooled)))
        elif settings.constraint == "supplied":
            selection = SelectionResult.supplied(settings.terms)
        phase = "operator"
        if settings.enabled:
            if settings.constraint == "selected" and selection.status != "selected":
                manifest["stages"]["operator"] = "skipped_no_structure"
            else:
                depths = config.data.depths or scenarios.depths.tolist()
                operator = stage("operator", lambda: train_operator(
                    scenarios, depths, None if settings.constraint == "none" else selection, settings.training,
                    evaporation_depth, config.problem.soil, device))
                (folder / "operator").mkdir(exist_ok=True)
                save_operator(folder / "operator" / "model.pt", operator)
                save_json(folder / "operator" / "history.json", finite_json(list(operator.history)))
                manifest["stages"]["operator"] = "completed"
        summary = dict(schema_version=2, workflow="scenarios", execution_status="completed", units=dict(CANONICAL_UNITS),
                       structure_source=settings.constraint if settings.enabled else "selected",
                       selection=None if selection is None else selection.summary(),
                       equation=None if selection is None else _equation_text(selection),
                       operator=dict(status=manifest["stages"]["operator"]) if operator is None else operator.summary(),
                       scenarios={split: scenarios.ids(split) for split in ("train", "validation", "test")},
                       test_scenarios="not used; score them once with 'soilwadi predict'")
        save_json(folder / "summary.json", finite_json(summary))
        manifest["status"] = "completed"
        return RunResult("completed", selection, InversionResult(), dict(directory=str(folder)), operator)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        manifest["stages"][phase] = "failed"
        save_json(folder / "summary.json", dict(schema_version=2, workflow="scenarios", execution_status="failed", error=manifest["error"]))
        raise
    finally:
        manifest.update(elapsed_seconds=time.monotonic() - started, finished_utc=_utc_now())
        save_json(folder / "manifest.json", finite_json(manifest))


def predict(model, source, depths=None, split=None, device="cpu") -> dict:
    """Continuous prediction for a scenario file, or for a forecast file without observations.

    Both start from the first water content at the sensor depths. For a scenario file the result
    also holds the RMSE at every requested depth that was observed.
    """
    trained = load_operator(model, device)
    spec = trained.operator.spec
    sensors = np.asarray(spec["sensor_depths"])
    depths = np.asarray(sensors if depths is None else depths, dtype=float)
    with np.load(source, allow_pickle=False) as archive:
        observed = "theta" in archive.files
        missing = set() if observed else set(PREDICTION_ARRAYS) - set(archive.files)
        if missing:
            raise ValueError(f"Forecast file is missing arrays: {sorted(missing)}")
        values = {} if observed else {name: archive[name] for name in PREDICTION_ARRAYS}
        ids = archive["scenario_ids"] if not observed and "scenario_ids" in archive.files else None
    nearest = lambda grid, wanted: np.abs(grid[None, :] - wanted[:, None])
    if observed:
        scenarios = load_scenarios(source)
        chosen = scenarios.ids(split) if split else scenarios.scenario_ids.tolist()
        if not chosen:
            raise ValueError(f"No {split} scenarios in {source}")
        rows = [scenarios.index(i) for i in chosen]
        distance = nearest(scenarios.depths, sensors)
        if distance.min(axis=1).max() > 5e-4:
            raise ValueError(f"The scenario file must contain the sensor depths {sensors.tolist()} m")
        start = int(np.argmin(np.abs(scenarios.times - scenarios.forcing_edges[0])))
        initial, forcing = scenarios.theta[rows, start][:, distance.argmin(axis=1)], forcing_of(scenarios, chosen)
        edges, times = scenarios.forcing_edges, scenarios.times
        ids = np.asarray(chosen)
    else:
        if split:
            raise ValueError("A forecast file has no splits")
        initial, edges, times = values["initial"], values["forcing_edges"], values["times"]
        if values["precipitation"].shape != values["evaporation"].shape or values["precipitation"].ndim != 2:
            raise ValueError("precipitation and evaporation must share the shape (n_scenarios, n_intervals)")
        forcing = np.stack((values["precipitation"], values["evaporation"]), axis=2)
        ids = np.asarray([f"forecast_{k}" for k in range(len(initial))]) if ids is None else ids
    theta = rollout(trained.operator, initial, forcing, edges, times, depths)
    low, high = np.asarray(spec["forcing_bounds"])
    outside = ((forcing < low - 1e-12) | (forcing > high + 1e-12)).any(axis=2)
    theta_low, theta_high = spec["theta_bounds"]
    result = dict(scenario_ids=ids, times=times, depths=depths, theta=theta,
                  forcing_outside_training=float(outside.mean()),
                  initial_outside_training=float(((initial < theta_low) | (initial > theta_high)).any(axis=1).mean()), rmse=None)
    if observed:
        distance = nearest(scenarios.depths, depths)
        known = distance.min(axis=1) <= 5e-4
        later = times > edges[0] + 1e-9  # the first observation is an input
        error = theta[:, later][:, :, known] - scenarios.theta[rows][:, later][:, :, distance.argmin(axis=1)[known]]
        result["rmse"] = {f"{d:g}": float(np.sqrt(np.mean(error[:, :, k] ** 2))) for k, d in enumerate(depths[known])}
    return result
