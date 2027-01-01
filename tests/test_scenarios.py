"""Multi-scenario data of one soil column and its pooled candidate library."""
from dataclasses import replace
import json

import numpy as np
import pytest
import yaml

from soilwadi.cli import main
from soilwadi.contracts import LibraryArtifact
from soilwadi.data import Observations
from soilwadi.datasets import validate_dataset
from soilwadi.experiment import load_experiment
from soilwadi.library import finite_difference_library, pool_libraries
from soilwadi.scenarios import ScenarioSet, coverage, load_scenarios, pool_scenarios
from soilwadi.selection import select


def field(z, t, phase):
    """Decaying modes, so theta_t = D theta_zz holds for every scenario with the same D."""
    D = 0.02
    return 0.25 + sum(a * np.exp(-D * k**2 * t) * np.cos(k * z + phase * k) for a, k in ((0.05, 3.0), (0.03, 7.0)))


def scenario_set(n=4, split=None):
    times, depths = np.linspace(0, 2, 81), np.linspace(0, 0.5, 26)
    theta = np.stack([field(depths[None, :], times[:, None], 0.7 * i) for i in range(n)])
    split = ["train"] * n if split is None else split
    return ScenarioSet(np.array([f"s{i}" for i in range(n)]), np.array(split), times, depths, theta,
                       np.array([0.0, 1.0, 2.0]), np.full((n, 2), 0.01), np.full((n, 2), 0.002))


def structure(selector):
    soil = "heterogeneous" if selector == "spatial_group" else "homogeneous"
    grouping = dict(min_group_size=60, win_size=0.02)
    raw = dict(schema_version=2, problem=dict(soil=soil), data=dict(path="unused.npz"),
               structure=dict(selector=selector, grouping=grouping))
    return load_experiment(raw).structure, soil


@pytest.mark.parametrize("selector", ["group", "spline", "spatial_group"])
def test_one_scenario_gives_exactly_the_single_profile_result(selector):
    scenarios = scenario_set(1)
    profile = scenarios.observations("s0")
    raw = finite_difference_library(profile.theta.T, profile.depths, profile.times, 3)
    single, pooled = LibraryArtifact(raw, raw.depth, raw.time), pool_scenarios(scenarios)
    for name in ("theta", "terms", "theta_t", "depth", "time"):
        assert np.array_equal(getattr(single.library, name), getattr(pooled.library, name))
    config, soil = structure(selector)
    a, b = select(single, config, soil), select(pooled, config, soil)
    assert (a.status, a.terms, a.diagnostics) == (b.status, b.terms, b.diagnostics)
    if a.coarse is not None:
        assert np.array_equal(a.coarse.coefficients, b.coarse.coefficients)


def test_pooling_recovers_a_term_shared_by_all_scenarios():
    config, soil = structure("spatial_group")
    result = select(pool_scenarios(scenario_set(6)), config, soil)
    assert result.terms == ("theta_zz",)
    assert np.median(result.coarse.coefficients[2]) == pytest.approx(0.02, rel=0.05)


def test_file_order_and_request_order_do_not_change_the_library():
    scenarios = scenario_set(5)
    order = np.array([3, 0, 4, 2, 1])
    per_scenario = ("scenario_ids", "split", "theta", "precipitation", "evaporation")
    shuffled = replace(scenarios, **{name: getattr(scenarios, name)[order] for name in per_scenario})
    expected = pool_scenarios(scenarios, ["s1", "s4", "s2"]).fingerprint
    assert pool_scenarios(shuffled, ["s2", "s1", "s4"]).fingerprint == expected
    assert pool_scenarios(scenarios, ["s1", "s4", "s3"]).fingerprint != expected


def test_held_out_scenarios_never_enter_selection():
    scenarios = scenario_set(4, ["train", "test", "train", "validation"])
    assert set(pool_scenarios(scenarios).library.scenario.ravel()) == {"s0", "s2"}
    for held_out in ("s1", "s3"):
        with pytest.raises(ValueError, match="training scenarios only"):
            pool_scenarios(scenarios, ["s0", held_out])
    changed = scenarios.theta.copy()
    changed[[1, 3]] = 0.3
    assert pool_scenarios(replace(scenarios, theta=changed)).fingerprint == pool_scenarios(scenarios).fingerprint


@pytest.mark.parametrize("chosen", [[], ["s0", "s0"], ["missing"]])
def test_scenario_choice_must_be_known_and_unique(chosen):
    with pytest.raises(ValueError):
        pool_scenarios(scenario_set(2), chosen)


def test_row_filters_keep_full_grid_derivatives():
    scenarios = scenario_set(2)
    every = pool_scenarios(scenarios).library
    some = pool_scenarios(scenarios, depths=[0.10, 0.30]).library
    rows = np.isclose(every.depth[:, 0], 0.10) | np.isclose(every.depth[:, 0], 0.30)
    assert np.array_equal(some.terms, every.terms[rows])
    with pytest.raises(ValueError, match="stencil"):
        pool_scenarios(scenarios, depths=[0.0, 0.10])


def test_rows_after_each_forcing_change_can_be_dropped():
    scenarios = scenario_set(2)
    kept = np.unique(pool_scenarios(scenarios, skip_after_forcing_change=0.05).library.time)
    dropped = sorted(set(scenarios.times[1:].round(9)) - set(kept.round(9)))
    assert dropped == pytest.approx([0.025, 0.05, 1.025, 1.05])


def test_scenario_labels_are_part_of_the_fingerprint():
    observed = scenario_set(1).observations("s0")
    raw = finite_difference_library(observed.theta.T, observed.depths, observed.times, 3)
    prints = {LibraryArtifact(lib, lib.depth, lib.time).fingerprint
              for lib in (raw, pool_libraries([raw], ["a"]), pool_libraries([raw], ["b"]))}
    assert len(prints) == 3


def test_pooling_rejects_ambiguous_input():
    observed = scenario_set(1).observations("s0")
    build = lambda order: finite_difference_library(observed.theta.T, observed.depths, observed.times, order)
    for libraries, ids in (([], []), ([build(3)], ["a", "b"]), ([build(3)] * 2, ["a", "a"]),
                           ([build(3), build(2)], ["a", "b"]), ([pool_libraries([build(3)], ["a"])], ["b"])):
        with pytest.raises(ValueError):
            pool_libraries(libraries, ids)


def test_pooled_library_saves_scenario_labels(tmp_path):
    library = pool_scenarios(scenario_set(2)).library
    library.save(tmp_path / "library.npz")
    with np.load(tmp_path / "library.npz", allow_pickle=False) as archive:
        assert np.array_equal(archive["scenario"], library.scenario)


def test_coverage_counts_depths_and_scenarios_per_water_content_bin():
    times, depths = np.linspace(0, 1, 11), np.linspace(0, 0.5, 6)
    theta = np.empty((2, 11, 6))
    theta[0], theta[1] = 0.205, 0.215
    theta[1, :, 3] = 0.205  # only this depth is visited at 0.205 by both scenarios
    ids, forcing = np.array(["a", "b"]), np.zeros((2, 1))
    scenarios = ScenarioSet(ids, np.array(["train", "train"]), times, depths, theta, np.array([0.0, 1.0]), forcing, forcing)
    report = coverage(pool_scenarios(scenarios), bin_width=0.01)
    assert (report["scenarios"], report["bins"], report["bins_shared_by_all_depths"]) == (2, 2, 1)
    assert report["mean_depth_share"] == pytest.approx(0.75)
    assert report["single_scenario_cell_share"] == pytest.approx(2 / 3)
    assert [d["bins"] for d in report["per_depth"]] == [2, 1]
    observed = scenarios.observations("a")
    raw = finite_difference_library(observed.theta.T, observed.depths, observed.times, 3)
    with pytest.raises(ValueError, match="pooled"):
        coverage(LibraryArtifact(raw, raw.depth, raw.time))


@pytest.mark.parametrize("change", [
    dict(scenario_ids=np.array(["s0", "s0"])), dict(scenario_ids=np.array([0, 1])),
    dict(split=np.array(["train", "holdout"])), dict(theta=np.full((2, 81, 25), 0.2)),
    dict(theta=np.full((2, 81, 26), 20.0)), dict(theta=np.full((2, 81, 26), np.nan)),
    dict(times=np.linspace(2, 0, 81)), dict(forcing_edges=np.array([0.0, 0.5, 2.0])),
    dict(forcing_edges=np.array([0.0, 1.01, 2.02])), dict(precipitation=np.full((2, 2), -0.1)),
    dict(evaporation=np.zeros((2, 3)))])
def test_invalid_scenarios_are_rejected(change):
    with pytest.raises(ValueError):
        replace(scenario_set(2), **change)


def write_folder(folder, scenarios, **changes):
    folder.mkdir()
    np.savez(folder / "scenarios.npz", **vars(scenarios))
    metadata = dict(schema_version=1, name="demo", kind="synthetic", observations="scenarios.npz",
                    units=dict(time="day", depth="m", water_content="fraction"), depth_positive="down",
                    time_origin="start_of_simulation", source="Generated for tests", license="CC0-1.0",
                    column=dict(lower_boundary="free_drainage", vegetation="none", evaporation_depth=0.03,
                                evaporation_kind="potential"))
    metadata.update(changes)
    metadata = {key: value for key, value in metadata.items() if value is not None}
    (folder / "metadata.yaml").write_text(yaml.safe_dump(metadata), encoding="utf-8")
    return folder


def test_scenario_folder_round_trip_and_command_line_report(tmp_path, capsys):
    scenarios = scenario_set(4, ["train", "train", "validation", "test"])
    folder = write_folder(tmp_path / "column", scenarios)
    loaded = load_scenarios(folder / "scenarios.npz")
    assert all(np.array_equal(value, getattr(loaded, name)) for name, value in vars(scenarios).items())
    assert isinstance(loaded.observations("s1"), Observations)
    main(["validate-data", str(folder)])
    report = json.loads(capsys.readouterr().out)
    assert report["shape"] == [4, 81, 26]
    assert report["scenarios"] == dict(train=2, validation=1, test=1)
    assert report["column"]["lower_boundary"] == "free_drainage"


@pytest.mark.parametrize("column", [None, {}, dict(lower_boundary="free_drainage"),
    dict(lower_boundary="free_drainage", vegetation="none", evaporation_depth=-1, evaporation_kind="potential"),
    dict(lower_boundary="free_drainage", vegetation="none", evaporation_depth=0.03, evaporation_kind="guess")])
def test_scenario_folder_must_describe_its_column(tmp_path, column):
    with pytest.raises(ValueError, match="column"):
        validate_dataset(write_folder(tmp_path / "column", scenario_set(2), column=column))


def test_missing_arrays_are_named(tmp_path):
    arrays = {k: v for k, v in vars(scenario_set(2)).items() if k != "evaporation"}
    np.savez(tmp_path / "scenarios.npz", **arrays)
    with pytest.raises(ValueError, match="evaporation"):
        load_scenarios(tmp_path / "scenarios.npz")
