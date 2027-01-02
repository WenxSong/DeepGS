# Project history

This page collects everything about earlier versions: former names, how to move from `deepgs`, how to run the published pipelines, where the original code went, and the checks made for each version. You do not need it to use SoilWaDi; start with the [user guide](two_stage_guide.md) instead.

- [Names](#names)
- [Moving from `deepgs`](#moving-from-deepgs)
- [Running the published pipelines](#running-the-published-pipelines)
- [From the original code to this package](#from-the-original-code-to-this-package)
- [Local files moved in October 2026](#local-files-moved-in-october-2026)
- [Development phases](#development-phases)
- [Checks by version](#checks-by-version)

## Names

| Since | Repository | Package | What changed |
|---|---|---|---|
| October 2021 | `DNN_GSR` | none | Code of the first paper |
| November 2026 | `DeepGS` | `deepgs` 0.1.0 (DeepGS Toolkit) | One PyTorch package for all four methods |
| 31 December 2026 | `DeepGS` | `deepgs` 0.2.0 | Array interface, rainfall operator, first PyPI release |
| 1 January 2027 | `SoilWaDi` | `soilwadi` 0.3.0 | New name only |

DeepGS now refers only to the method published in 2023.

Links to both old repository names redirect to the new address, including links in published papers. This works only as long as no new repository called `DNN_GSR` or `DeepGS` is created under the same account. To update a clone that still uses an old address:

```bash
git remote set-url origin https://github.com/WenxSong/SoilWaDi.git
```

## Moving from `deepgs`

Replace `deepgs` with `soilwadi` in three places:

| | Before | Now |
|---|---|---|
| Install | `pip install deepgs` | `pip install soilwadi` |
| Python | `import deepgs` | `import soilwadi` |
| Command line | `deepgs run config.yaml` | `soilwadi run config.yaml` |

Functions, configuration files and saved models are unchanged. In particular, `pipeline: deepgs` in a configuration names the published method and stays as it is.

The last `deepgs` release, 0.2.1, only installs `soilwadi` and forwards to it with a reminder, so older scripts keep working.

## Running the published pipelines

Each paper used its own sequence of steps. These sequences are kept as four pipelines, separate from the two-stage workflow:

```bash
soilwadi legacy configs/gsr_fd_loam.yaml --device cpu --output intermediate/runs/gsr_fd_loam
```

| `pipeline` | Method | Example configuration |
|---|---|---|
| `gsr` | DNN-GSR | `gsr_fd_loam.yaml`, `gsr_dnn_loam.yaml` |
| `deepgs` with `soil: homogeneous` | DeepGS | `deepgs_homogeneous.yaml` |
| `deepgs` with `soil: heterogeneous`, or `extended_deepgs` | Extended-DeepGS | `deepgs_heterogeneous.yaml` |
| `spline_sr` | Spline-SR | `spline_sr_loam.yaml` |

- These configurations have their own format, without `schema_version: 2`. Relative data paths start from the folder where the command is run.
- The alternating training of DeepGS exists only here. The two-stage workflow selects the structure once.
- Results are labelled `legacy` and are not pooled with two-stage results.
- The example configurations read research simulations that are [not distributed](data_provenance.md).
- `soilwadi CONFIG.yaml` without a command still starts a published pipeline, with a warning.

## From the original code to this package

The original code of the four papers is public:

| Method | Code and data |
|---|---|
| DNN-GSR | [Zenodo 6326578](https://doi.org/10.5281/zenodo.6326578), [repository before the update](https://github.com/WenxSong/SoilWaDi/tree/32058cc16ae3493598d7a775f75d8b390eda4c01) |
| DeepGS | [Zenodo 7322163](https://doi.org/10.5281/zenodo.7322163) |
| Extended-DeepGS | [Zenodo 14551650](https://doi.org/10.5281/zenodo.14551650) |
| Spline-SR | [Zenodo 22866803](https://doi.org/10.5281/zenodo.22866803) |

To reproduce a published number exactly, use these versions. The first two papers used TensorFlow 1, which runs only on old Python versions, so this package was rewritten in PyTorch.

### Where each file went

| Original file | Now in | Notes |
|---|---|---|
| Grouping and SGTR from `sources_SGTR/`, `DeepGS.py`, `dnn-gsr/` | `grouping.py`, `sparse.py` | Three copies merged; grouping unified to non-overlapping windows |
| Three copies of the `VG_*` formulas | `physics.py` | Uses the corrected D(θ), with a numerical check in the tests |
| `sources_SGTR/auto_diff.py`, `finite_diff.py` | `library.py`, `pinn.py` | Mini-batch Adam replaced by full-batch, with optional L-BFGS |
| `DeepGS.py` | `pipelines.run_deepgs` | Follows Algorithm 2 of the paper: no reinitialization, and branch networks rebuilt only when the structure changes |
| `main.py`, `Extended_DeepGS_0918.py` | `pipelines.run_extended_deepgs` | Per-group denormalization corrected; unused `ada` code removed. This method normalizes each group separately, so its AIC constant (10^1.2) cannot be compared with that of the other methods |
| `spline-sr/*`, `numerical_data_DNN_DIFF.py` | `sparse.py`, `inversion.py`, `pipelines.run_spline_sr` | Hard-coded cases and three-term structure removed; signs moved to the configuration; resuming from a checkpoint not carried over |
| `dnn-gsr/step3_poly_fit_coef.py` | `pipelines.polynomial_curve` | |

### Acceptance checks

Each method had to pass these checks when it was moved:

| Check | Status |
|---|---|
| K′, D and D′ agree with numerical differentiation | Passed |
| DNN-GSR, finite differences on the loam simulation: selects θ_z, θ_zz and θ_z² | Passed |
| Spline-SR, 14-term finite-difference library of the same simulation: selects the same three terms | Passed |
| Extended-DeepGS regression, finite differences and a 5%-noise network library of the same simulation: selects the same three terms | Passed |
| Noise experiments of DeepGS, Extended-DeepGS and Spline-SR: recovery rates and errors as published | Open; needs the complete published configurations |

## Local files moved in October 2026

On 31 October 2026, research data, run outputs, old reports and packages were moved from the repository root into `intermediate/`, which Git ignores. This concerns only the author's computer.

- `intermediate/layout_migration_20261031.json` lists the old and new path of every file with its hash.
- The original data folder is in `intermediate/data/`, with its own README and manifest.
- Saved runs, reports and packages were not edited. They may still name the old `data/`, `runs/` or `dist/` folders; look up the new location in the list above.
- A benchmark run resumes only when its source and configuration match, so moved results are records. Use a new output folder to run them again.
- Candidate libraries cached in `intermediate/diag/` before the move contain no time coordinate. It is inferred from the script that wrote them and checked against row count and depth.

## Development phases

| Phase | Result |
|---|---|
| P0, P1 | Two-stage configuration with strict validation, units and coordinates, three selectors, fixed term order |
| P2 | Fixed-structure inversion with network and signed polynomial coefficients; heterogeneous additive and fusion networks |
| P3 | Differentiable cubic B-spline inversion |
| P4 | Shared Python and command-line entry, packaged templates, model loading |
| P5 | Full regression tests, packaging, MIT license, citation and CI |

Design notes are kept locally in `intermediate/planning/`, and early diagnostics, including failed cases, in `intermediate/history/validation_20261031.md`.

## Checks by version

What the current version has passed is in [what has been verified](release_validation.md). Skipped tests need research data that are not distributed.

### 31 October 2026: two-stage workflow

| Check | Result |
|---|---|
| Local full regression | 218 passed |
| Unpacked source package without research data | 194 passed, 24 skipped |
| Wheel installed outside the repository: `methods`, seven templates, one inversion, loading and predicting | Passed |

### 1 November 2026: common dataset format

Added dataset folders with `metadata.yaml` and the command `validate-data`. Six soil-column records were converted to this format; all water contents and depths match the original files.

| Check | Result |
|---|---|
| Local full regression | 270 passed |
| Source package without research data | 246 passed, 24 skipped |

### 2 November 2026: English documents

Documents and report text were translated, and long functions were split without changing settings, messages or output formats.

| Check | Result |
|---|---|
| Local full regression | 270 passed |
| Source package without research data | 246 passed, 24 skipped |
| Wheel installed outside the repository: `methods`, `init`, demo run with inversion | Passed |

### 31 December 2026: version 0.2.0

Added `discover` for NumPy arrays, pooling of rainfall scenarios, and the operator. Existing two-stage configurations behave as before.

| Check | Result |
|---|---|
| Local full regression | 352 passed |
| Wheel in a new environment with current releases of all dependencies (NumPy 2.6, pandas 3.1, SciPy 1.18, scikit-learn 1.10, PyTorch 2.16; Windows, CPU) | 327 passed, 25 skipped |
| `twine check --strict` on both packages | Passed |
| Front-page example and command line from an empty folder | Passed |

### 1 January 2027: version 0.3.0

Renamed from `deepgs` to `soilwadi`. Method names and `pipeline` names were kept.

| Check | Result |
|---|---|
| Local full regression | 352 passed |
| Wheel in a new environment (Windows, CPU) | 327 passed, 25 skipped |
| Same small cases with `deepgs` 0.2.0 and `soilwadi` 0.3.0: homogeneous and heterogeneous inversion, rainfall operator | Selected terms and all compared numbers identical |
| Models saved by `deepgs` 0.2.0, loaded with `soilwadi` 0.3.0 | Same predictions |
| `deepgs` 0.2.1 after an upgrade from 0.2.0: imports, submodules and commands | Work, with a reminder to switch |
| Front-page example and command line from an empty folder | Passed |
