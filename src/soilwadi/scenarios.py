"""Several rainfall scenarios observed on one soil column, pooled for structure selection.

Every scenario is differentiated on its own; rows are pooled only afterwards. Whole scenarios
are assigned to train, validation or test, and structure selection may use training ones only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .contracts import LibraryArtifact
from .data import Observations
from .library import finite_difference_library, pool_libraries

SPLITS = ("train", "validation", "test")
NUMERIC_ARRAYS = ("times", "depths", "theta", "forcing_edges", "precipitation", "evaporation")
SCENARIO_ARRAYS = ("scenario_ids", "split", *NUMERIC_ARRAYS)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class ScenarioSet:
    """theta is (n_scenarios, n_times, n_depths); forcing is one rate in m/day per interval."""

    scenario_ids: np.ndarray
    split: np.ndarray
    times: np.ndarray
    depths: np.ndarray
    theta: np.ndarray
    forcing_edges: np.ndarray
    precipitation: np.ndarray
    evaporation: np.ndarray

    def __post_init__(self):
        for name in ("scenario_ids", "split"):
            values = np.asarray(getattr(self, name))
            _require(values.ndim == 1 and values.dtype.kind == "U", f"Scenario {name} must be a one-dimensional text array")
        for name in NUMERIC_ARRAYS:
            values = np.asarray(getattr(self, name))
            _require(values.dtype.kind in "iuf" and np.isfinite(values).all(), f"Scenario {name} must contain finite numbers")
        n = self.scenario_ids.size
        _require(n > 0 and np.unique(self.scenario_ids).size == n and all(self.scenario_ids),
                 "Scenario ids must be nonempty and unique")
        _require(self.split.shape == (n,) and set(self.split.tolist()) <= set(SPLITS), f"Scenario split must be one of {SPLITS}")
        for name in ("times", "depths", "forcing_edges"):
            values = getattr(self, name)
            _require(values.ndim == 1 and values.size >= 2 and (np.diff(values) > 0).all() and (values >= 0).all(),
                     f"Scenario {name} must have at least two nonnegative, strictly increasing values")
        _require(self.theta.shape == (n, self.times.size, self.depths.size),
                 "Scenario theta must have shape (n_scenarios, n_times, n_depths)")
        _require((self.theta >= 0).all() and (self.theta <= 1).all(), "Water content must be a fraction in [0,1]")
        steps = np.diff(self.forcing_edges)
        _require(np.allclose(steps, steps[0]), "Forcing intervals must have equal length")
        nearest = np.abs(self.forcing_edges[:, None] - self.times[None, :]).min(axis=1)
        _require((nearest < 1e-9).all(), "Every forcing interval must start and end at an observation time")
        for name in ("precipitation", "evaporation"):
            values = getattr(self, name)
            _require(values.shape == (n, steps.size) and (values >= 0).all(),
                     f"Scenario {name} must be nonnegative with shape (n_scenarios, n_intervals)")

    def ids(self, split: str) -> list[str]:
        _require(split in SPLITS, f"Unknown split: {split}")
        return self.scenario_ids[self.split == split].tolist()

    def index(self, scenario_id: str) -> int:
        found = np.flatnonzero(self.scenario_ids == scenario_id)
        _require(found.size == 1, f"Unknown scenario: {scenario_id}")
        return int(found[0])

    def observations(self, scenario_id: str) -> Observations:
        """One scenario in the single-profile form used by the rest of the package."""
        return Observations(self.times, self.depths, self.theta[self.index(scenario_id)])


def load_scenarios(path: str | Path) -> ScenarioSet:
    """Read the required arrays without loading pickled or extra ones."""
    with np.load(path, allow_pickle=False) as archive:
        missing = set(SCENARIO_ARRAYS) - set(archive.files)
        _require(not missing, f"Scenario file is missing required arrays: {sorted(missing)}")
        return ScenarioSet(**{name: archive[name] for name in SCENARIO_ARRAYS})


def _training_ids(scenarios: ScenarioSet, scenario_ids: Sequence[str] | None) -> list[str]:
    """Sorted ids, so that neither file order nor request order can change a result."""
    chosen = scenarios.ids("train") if scenario_ids is None else list(scenario_ids)
    _require(bool(chosen) and len(set(chosen)) == len(chosen), "Choose at least one scenario, each once")
    held_out = [i for i in chosen if scenarios.split[scenarios.index(i)] != "train"]
    _require(not held_out, f"Structure selection may use training scenarios only: {held_out}")
    return sorted(chosen)


def pool_scenarios(scenarios: ScenarioSet, scenario_ids: Sequence[str] | None = None,
                   depths: Sequence[float] | None = None, max_order: int = 3,
                   skip_after_forcing_change: float = 0.0) -> LibraryArtifact:
    """Finite-difference library of the chosen training scenarios, all by default.

    Derivatives use the full depth grid; depths then limits the rows that are kept, for example
    to stay below the evaporating layer. skip_after_forcing_change drops rows that follow the
    start of a forcing interval by at most that many days, where theta_t may jump.
    """
    libraries, ids = [], _training_ids(scenarios, scenario_ids)
    for scenario_id in ids:
        observed = scenarios.observations(scenario_id)
        library = finite_difference_library(observed.theta.T, observed.depths, observed.times, max_order)
        keep = np.ones(len(library.theta), dtype=bool)
        if depths is not None:
            distance = np.abs(library.depth - np.asarray(depths, dtype=float)[None, :])
            missing = np.asarray(depths, dtype=float)[distance.min(axis=0) > 5e-4]
            _require(missing.size == 0, f"Depths without a derivative stencil: {missing.tolist()}")
            keep &= distance.min(axis=1) <= 5e-4
        if skip_after_forcing_change > 0:
            elapsed = library.time - scenarios.forcing_edges[None, :-1]
            keep &= ~((elapsed > 1e-9) & (elapsed <= skip_after_forcing_change + 1e-9)).any(axis=1)
        libraries.append(library.take(keep))
    pooled = pool_libraries(libraries, ids)
    return LibraryArtifact(pooled, pooled.depth, pooled.time)


def coverage(artifact: LibraryArtifact, bin_width: float = 0.01) -> dict:
    """How far water content and depth vary independently in a pooled library.

    A cell is one depth and one water-content bin. Coefficients can be compared between depths
    only where several depths visit the same bin, and terms can be separated within a cell only
    when several scenarios reach it under different gradients.
    """
    library = artifact.library
    _require(library.scenario is not None, "Coverage needs a library pooled from scenarios")
    depths, depth_index = np.unique(np.round(library.depth[:, 0], 9), return_inverse=True)
    ids, scenario_index = np.unique(library.scenario[:, 0], return_inverse=True)
    bins = np.floor(library.theta[:, 0] / bin_width + 1e-9).astype(int)
    first = bins.min()
    visited = np.zeros((depths.size, bins.max() - first + 1, ids.size), dtype=bool)
    visited[depth_index, bins - first, scenario_index] = True
    scenarios_per_cell = visited.sum(axis=2)
    occupied = scenarios_per_cell > 0
    in_any = occupied.any(axis=0)
    per_depth = [dict(depth=float(depth), theta_min=float(library.theta[depth_index == i, 0].min()),
                      theta_max=float(library.theta[depth_index == i, 0].max()),
                      bins=int(occupied[i].sum()), median_scenarios_per_bin=float(np.median(scenarios_per_cell[i][occupied[i]])))
                 for i, depth in enumerate(depths)]
    return dict(scenarios=int(ids.size), bin_width=bin_width, bins=int(in_any.sum()),
                bins_shared_by_all_depths=int(occupied.all(axis=0).sum()),
                mean_depth_share=float(occupied[:, in_any].mean()),
                median_scenarios_per_cell=float(np.median(scenarios_per_cell[occupied])),
                single_scenario_cell_share=float((scenarios_per_cell[occupied] == 1).mean()), per_depth=per_depth)
