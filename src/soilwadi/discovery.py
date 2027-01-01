"""Discover an equation from arrays in memory, without configuration files or output folders."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np

from .artifacts import LoadedModel, save_inversion, save_selection
from .contracts import CANONICAL_UNITS, InversionResult, LibraryArtifact, SelectionResult
from .data import Observations
from .datasets import validate_observations
from .experiment import load_experiment
from .selection import select
from .template_api import _merge, build_template
from .utils import resolve_device
from .workflow import _check_differentiation_inputs, _equation_text, _invert_frozen_structure, build_library

SECTIONS = ("preprocess", "library", "structure", "inversion")


@dataclass(frozen=True)
class Discovery:
    """The selected equation and, when they were inverted, its coefficients."""

    selection: SelectionResult
    inversion: InversionResult
    observations: Observations
    library: LibraryArtifact

    @property
    def terms(self) -> tuple[str, ...]:
        return self.selection.terms

    @property
    def equation(self) -> str:
        return _equation_text(self.selection)

    @property
    def coarse(self) -> dict[str, np.ndarray]:
        """First estimates from structure selection: one value per water-content group.

        Keys are "theta" (group centres), "depth" for heterogeneous soil, and every selected term.
        """
        estimate = self.selection.coarse
        if estimate is None or not self.terms:
            return {}
        centres = dict(theta=np.asarray(estimate.theta_centers))
        if estimate.depth_centers is not None:
            centres["depth"] = np.asarray(estimate.depth_centers)
        return {**centres, **{name: estimate.coefficients[k] for name, k in zip(self.terms, estimate.active)}}

    @property
    def model(self) -> LoadedModel:
        if self.inversion.status != "completed":
            raise ValueError(f"No coefficients are available: selection {self.selection.status}, inversion {self.inversion.status}")
        return LoadedModel(self.inversion.field, self.inversion.coefficients, self.terms, dict(CANONICAL_UNITS), "selected")

    def coefficients(self, theta, z=None) -> dict[str, np.ndarray]:
        """Coefficient of every term at water content theta; heterogeneous soil also needs depth z.

        Warns when theta lies outside the observed water contents, where no data support the values.
        """
        low, high = self.observations.theta.min(), self.observations.theta.max()
        if np.any(np.asarray(theta) < low) or np.any(np.asarray(theta) > high):
            warnings.warn(f"Some water contents lie outside the observed range {low:.4g}-{high:.4g}; "
                          "the coefficients there are extrapolated and can be wrong", stacklevel=2)
        shape = np.broadcast_shapes(np.shape(theta), () if z is None else np.shape(z))
        values = self.model.evaluate_coefficients(theta, z)
        return {name: values[:, k].reshape(shape) for k, name in enumerate(self.terms)}

    def predict(self, z, t) -> np.ndarray:
        """Reconstructed water content at depths z (m) and times t (days)."""
        return self.model.predict(z, t)

    def save(self, folder) -> Path:
        """Write the results to a new folder; reload with soilwadi.load_model(folder/inversion/model.pt)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        save_selection(folder, self.selection, self.library)
        save_inversion(folder, self.inversion, self.observations, self.selection)
        return folder


def discover(times, depths, theta, *, soil="homogeneous", selector=None, coefficient_form="network", invert=True,
             differentiation="dnn", budget="full", settings=None, device="auto") -> Discovery:
    if selector is None:
        selector = "spatial_group" if soil == "heterogeneous" else "group"
    raw = build_template(selector, coefficient_form, soil=soil, budget=budget, selection_only=not invert)
    raw["preprocess"]["differentiation"] = differentiation
    unknown = set(settings or {}) - set(SECTIONS)
    if unknown:
        raise ValueError(f"settings may contain only {', '.join(SECTIONS)}; got {', '.join(sorted(unknown))}")
    _merge(raw, settings or {})
    config = load_experiment(raw)
    observations = validate_observations(Observations(*(np.array(a, dtype=float) for a in (times, depths, theta))))
    _check_differentiation_inputs(config, observations)
    target = resolve_device(None if device == "auto" else device)
    library = build_library(config, observations, target)
    selection = select(library, config.structure, config.problem.soil)
    inversion = InversionResult()
    if config.inversion.enabled:
        inversion = _invert_frozen_structure(config, observations, selection, target)
    return Discovery(selection, inversion, observations, library)
