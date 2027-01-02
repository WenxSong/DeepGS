# Benchmarks

Scripts for testing the published pipelines and the parts of the tool separately. Install with `pip install -e ".[dev]"` and run them from the repository root.

Most scripts read research simulations that are [not distributed](../docs/data_provenance.md). Results go to `intermediate/runs/`, which Git ignores. Use a new output folder for every command, and run GPU jobs one after another.

| Question | Script |
|---|---|
| Do the published pipelines run, and what do they recover? | `run_suite.py` |
| Why does selection succeed or fail on a given candidate library? | `generate_library_cache.py`, `fixed_library.py` |
| How accurate is inversion when the correct terms are given? | `fixed_inversion.py`, `inversion_suite.py` |
| How do grouping windows affect selection with three sensors? | `coarse_sweep.py` |
| Summarize local results | `report.py` |

## Run the pipelines

```bash
python benchmarks/run_suite.py --preset smoke --device cpu --output intermediate/runs/smoke
python benchmarks/run_suite.py --preset pilot --device cuda --seeds 0 1 2 --output intermediate/runs/pilot
python benchmarks/run_suite.py --preset full --device cuda --seeds 0 1 2 --output intermediate/runs/full
```

| Preset | Training | Use |
|---|---|---|
| `smoke` | Tiny networks, a few steps | Check that everything runs |
| `pilot` | 1,000 field steps, shortened schedules | Find problems; a failure here says nothing about a fully trained method |
| `full` | Schedules of the example configurations | Real comparison; can take hours per case |

- Choose cases with `--cases`, for example `--cases heterogeneous`. The time limit is six hours per case (`--timeout`).
- Repeating a command resumes finished runs only if the source, configuration and input are the same. Incomplete runs are kept; use another folder to try again.
- Each run stores its configuration, file hashes, environment and time. `evaluation.json` holds the scientific result, separate from whether the run finished: a finished run with wrong terms is reported as wrong.
- If a run was stopped from outside, its manifest may still say `running`; `status.json` of the suite records time limits.
- `--fusion-hidden 40 40` lets θ and z interact in heterogeneous runs (experimental). Compare it with the default on the same data and training.

## Selection on a fixed library

```bash
python benchmarks/generate_library_cache.py --device cuda --output intermediate/runs/library_cache
python benchmarks/fixed_library.py --cache-dir intermediate/runs/library_cache --output intermediate/runs/fixed_library
```

The first command trains the networks and is the slow part; the second only repeats the selection. It replaces single derivatives by finite differences of the clean simulation to see which one causes an error.

- It uses 21 depths from 0.05 to 0.25 m at all times after the first, 209,979 rows for the loam simulation. `--time-stride` changes this and is recorded.
- It covers only the clean loam case with seed 1.
- Finite differences are a numerical reference, not exact derivatives, and the mixed derivatives need not belong to one consistent field.
- Ridge and threshold settings stay fixed while ε changes.

The scan for three sensors covers two soils, noise of 0 and 10%, two seeds and four grouping windows, with 20,000 training steps per network:

```bash
python benchmarks/coarse_sweep.py --device cuda --output intermediate/runs/coarse_sweep
```

## Inversion with the correct terms

```bash
python benchmarks/fixed_inversion.py --output intermediate/runs/fixed_inversion
```

This uses every fifth time and separates three sources of error:

1. How well each form can describe the known coefficient functions, at 200 water contents.
2. Inversion with finite differences in space and a time derivative computed from the known equation.
3. The same with finite differences in time as well.

Its spline fit is a simple linear fit, and its nonnegative cubic uses the evaluated range of θ. Neither is identical to the inversion in the package.

```bash
python benchmarks/inversion_suite.py --device cuda --output intermediate/runs/inversion_comparison
```

This compares `network` and `polynomial` with full training (20,000 epochs; noise 0 and 5%; seeds 0, 1 and 2). Both start from the same field network, observations and collocation points. They differ in constraints and optimizer as well as in form, so the result compares the two as implemented. Errors at four withheld depths measure interpolation within one simulation. `--epochs 2 --seeds 0 --noise 0` only checks that it runs.

## Report

```bash
python benchmarks/report.py --output intermediate/history/report_refresh
```

This summarizes the local runs as Markdown and JSON. Existing reports are never overwritten.

## How to read the results

- Report correct, missing and extra terms separately.
- Coefficient errors are relative L2 errors over a stated range of θ, with the number of valid points. A missing reference is not a success.
- Results used to develop the methods are not an independent test.
- State fit seeds and noise seeds. Five networks averaged by DNN-GSR are one experiment, not five.
- `f3_vs_df2_relative_gap` checks the relation f₃ = df₂/dθ for homogeneous soil. It is a check, not a constraint.
- Heterogeneous coefficients are compared along the predicted water contents, not over a complete θ–z surface.
- No limit has been set for an acceptable coefficient error.
