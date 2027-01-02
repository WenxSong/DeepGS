# Benchmarks

Scripts for evaluating the published pipelines and the individual components of SoilWaDi. Install the development version with `pip install -e ".[dev]"` and run them from the repository root.

Most scripts require research simulations that are [not distributed](../docs/data_provenance.md). Results are written to `intermediate/runs/`, which is excluded from Git. Use a new output folder for every command, and run GPU jobs sequentially.

| Question | Script |
|---|---|
| Which equation structures do the published pipelines identify? | `run_suite.py` |
| Which derivatives cause structure selection to fail for a given candidate library? | `generate_library_cache.py`, `fixed_library.py` |
| How accurate is coefficient inversion for the correct equation structure? | `fixed_inversion.py`, `inversion_suite.py` |
| How does the width of the grouping windows affect structure selection with three sensors? | `coarse_sweep.py` |
| Summary of local results | `report.py` |

## Published pipelines

```bash
python benchmarks/run_suite.py --preset smoke --device cpu --output intermediate/runs/smoke
python benchmarks/run_suite.py --preset pilot --device cuda --seeds 0 1 2 --output intermediate/runs/pilot
python benchmarks/run_suite.py --preset full --device cuda --seeds 0 1 2 --output intermediate/runs/full
```

| Preset | Training | Purpose |
|---|---|---|
| `smoke` | Very small networks, a few training steps | Functional test |
| `pilot` | 1,000 training steps for the field network, shortened schedules | Detection of problems; a failure does not characterize the fully trained method |
| `full` | Schedules of the example configurations | Quantitative comparison; may take several hours per case |

- Cases are selected with `--cases`, for example `--cases heterogeneous`. The time limit is six hours per case (`--timeout`).
- Repeating a command resumes finished runs only if the source, configuration and input are the same. Incomplete runs are retained; use another folder to repeat them.
- Each run stores its configuration, file hashes, environment and time. `evaluation.json` contains the scientific result separately from the completion status: a completed run that selects incorrect terms is reported as incorrect.
- If a run was terminated externally, its manifest may still contain the status `running`; `status.json` of the suite records exceeded time limits.
- `--fusion-hidden 40 40` represents an interaction between θ and z in heterogeneous cases (experimental). Compare it with the default architecture using identical data and training.

## Structure selection from a fixed candidate library

```bash
python benchmarks/generate_library_cache.py --device cuda --output intermediate/runs/library_cache
python benchmarks/fixed_library.py --cache-dir intermediate/runs/library_cache --output intermediate/runs/fixed_library
```

The first command trains the networks and accounts for most of the computing time. The second only repeats the structure selection and replaces individual derivatives by finite differences of the noise-free simulation, which identifies the derivative that causes an error.

- It uses 21 depths from 0.05 to 0.25 m at all times after the first, 209,979 rows for the loam simulation. `--time-stride` changes this and is recorded.
- It covers only the noise-free loam case with random seed 1.
- Finite differences are a numerical approximation and not exact derivatives. A library that combines derivatives from both sources need not correspond to one consistent water-content field.
- The ridge and threshold parameters remain fixed while the constant ε of the AIC-type criterion varies.

The experiment with three sensors covers two soils, noise levels of 0 and 10%, two random seeds and four widths of the grouping windows, with 20,000 training steps per network:

```bash
python benchmarks/coarse_sweep.py --device cuda --output intermediate/runs/coarse_sweep
```

## Coefficient inversion with the correct structure

```bash
python benchmarks/fixed_inversion.py --output intermediate/runs/fixed_inversion
```

This experiment uses every fifth observation time and separates three sources of error:

1. Approximation error: the accuracy with which each representation can describe the reference coefficient functions, evaluated at 200 water contents.
2. Inversion with spatial derivatives from finite differences and the time derivative computed from the reference equation.
3. Inversion with both spatial and time derivatives from finite differences.

The spline is fitted by linear least squares, and the nonnegative cubic polynomial is defined on the evaluated range of θ. Neither is identical to the inversion implemented in the package.

```bash
python benchmarks/inversion_suite.py --device cuda --output intermediate/runs/inversion_comparison
```

This experiment compares `network` and `polynomial` with full training (20,000 epochs; noise levels of 0 and 5%; random seeds 0, 1 and 2). Both start from the same field network and use the same observations and collocation points. They differ in their constraints and optimization as well as in the representation, so the comparison refers to the two implementations as a whole. Errors at four depths not used for training quantify the interpolation within one simulation. `--epochs 2 --seeds 0 --noise 0` serves as a functional test.

## Report

```bash
python benchmarks/report.py --output intermediate/history/report_refresh
```

This command summarizes the local runs in Markdown and JSON files. Existing reports are never overwritten.

## Interpretation of the results

- Report correct, missing and extra terms separately.
- Errors of the coefficient functions are relative L2 errors over a stated range of θ, reported with the number of valid points. A case without a reference solution must not be counted as successful.
- Cases that were used to develop the methods do not provide an independent validation.
- State the random seeds of the training and of the noise. An ensemble of five networks averaged by DNN-GSR is one experiment, not five.
- `f3_vs_df2_relative_gap` evaluates the theoretical relation f₃ = df₂/dθ for homogeneous soil. The relation is a diagnostic and is not imposed as a constraint.
- Coefficient functions of heterogeneous soils are compared at the predicted (θ, z) pairs and not over the complete θ–z domain.
- No threshold has been defined for an acceptable error of the coefficient functions.
