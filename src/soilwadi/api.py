"""Public entry points for the version-2 workflow."""


def discover(times, depths, theta, *, soil="homogeneous", selector=None, coefficient_form="network", invert=True,
             differentiation="dnn", budget="full", settings=None, device="auto"):
    """Discover the flow equation of one observed profile directly from arrays.

    Parameters
    ----------
    times : (nt,) array, days, increasing
    depths : (nz,) array, metres, positive downward, increasing
    theta : (nt, nz) array, volumetric water content as a fraction
    soil : "homogeneous", or "heterogeneous" when coefficients also depend on depth
    selector : "group", "spline" (homogeneous) or "spatial_group" (heterogeneous); chosen from soil by default
    coefficient_form : "network", "polynomial" or "bspline"; heterogeneous soil supports only "network"
    invert : False stops after the equation structure has been selected
    differentiation : "dnn" fits a network first and tolerates noise and uneven depths;
        "fd" uses finite differences, is much faster and needs at least five equally spaced depths and little noise
    budget : "full" trains for 20,000 steps per stage; "quickstart" only checks that everything runs
    settings : optional dict overriding any preprocess, library, structure or inversion setting
    device : "auto", "cpu" or "cuda"

    Returns
    -------
    Discovery with .terms, .equation, .coarse (first estimates) and .save(folder); after inversion also
    .coefficients(theta) and .predict(z, t)
    """
    from .discovery import discover as execute
    return execute(times, depths, theta, soil=soil, selector=selector, coefficient_form=coefficient_form, invert=invert,
                   differentiation=differentiation, budget=budget, settings=settings, device=device)


def run(config, *, device=None, output=None):
    """Run the two-stage workflow from a configuration path, mapping or dataclass."""
    from .workflow import run as execute
    return execute(config, device=device, output=output)


def select(library, config, soil="homogeneous"):
    """Select a structure from an existing candidate library."""
    from .selection import select as execute
    return execute(library, config, soil)


def invert(observations, selection, config, *, soil="homogeneous", device="cpu"):
    """Invert an explicitly fixed support; reference equations are not inferred."""
    from dataclasses import asdict
    from .experiment import load_experiment, InversionConfig
    from .contracts import SelectionResult
    from .datasets import validate_observations
    from .fixed_inversion import invert as execute
    raw = asdict(config) if isinstance(config, InversionConfig) else config
    selector = "spatial_group" if soil == "heterogeneous" else "group"
    # Reuse schema-2 validation by wrapping the inversion section in a minimal experiment.
    validated = load_experiment(dict(schema_version=2, data=dict(path="__provided_observations__"),
                                     library=dict(max_order=4), problem=dict(soil=soil),
                                     structure=dict(selector=selector), inversion=raw)).inversion
    validate_observations(observations)
    if not isinstance(selection, SelectionResult):
        selection = SelectionResult.supplied(selection)
    return execute(observations, selection, validated, soil=soil, device=device)


def load_operator(path, device="cpu"):
    """Reload a trained operator, with its coefficients when it was constrained by an equation."""
    from .operator_training import load_operator as execute
    return execute(path, device)


def predict(model, source, depths=None, split=None, device="cpu"):
    """Predict with a saved operator from a scenario file or a forecast file."""
    from .scenario_workflow import predict as execute
    return execute(model, source, depths, split, device)


def load_model(path, device="cpu"):
    """Reload a saved inversion model for coefficient evaluation and prediction."""
    from .artifacts import load_model as execute
    return execute(path, device=device)
