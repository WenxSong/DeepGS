# Project history

This document records the development of SoilWaDi: former names, migration from `deepgs`, the published pipelines, the correspondence between the original code and this package, and the verification of each version. It is not required for using the software; see the [user guide](two_stage_guide.md) instead.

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
| November 2026 | `DeepGS` | `deepgs` 0.1.0 (DeepGS Toolkit) | Integration of the four methods in one PyTorch package |
| 31 December 2026 | `DeepGS` | `deepgs` 0.2.0 | Interface for NumPy arrays, neural operator for new rainfall, first release on PyPI |
| 1 January 2027 | `SoilWaDi` | `soilwadi` 0.3.0 | Change of name only |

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

The last release of `deepgs`, 0.2.1, only installs `soilwadi`, forwards all imports and commands to it and displays a notice, so existing scripts remain functional.

## Running the published pipelines

Each paper used its own training sequence. These sequences are available as four published pipelines, separate from the two-stage workflow:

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
- The alternating training of DeepGS is available only in this form, because the two-stage workflow selects the structure once.
- Results are labelled `legacy` and are not combined with those of the two-stage workflow.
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

Use these versions to reproduce published values exactly. The code of the first two papers requires TensorFlow 1, which supports only old Python versions, so SoilWaDi was reimplemented in PyTorch.

### Correspondence of files

| Original file | Now in | Notes |
|---|---|---|
| Grouping and SGTR from `sources_SGTR/`, `DeepGS.py`, `dnn-gsr/` | `grouping.py`, `sparse.py` | Three implementations merged; grouping unified to non-overlapping windows |
| Three implementations of the van Genuchten–Mualem functions `VG_*` | `physics.py` | Corrected soil water diffusivity D(θ), verified numerically in the tests |
| `sources_SGTR/auto_diff.py`, `finite_diff.py` | `library.py`, `pinn.py` | Mini-batch training with Adam replaced by full-batch training, with optional L-BFGS |
| `DeepGS.py` | `pipelines.run_deepgs` | Follows Algorithm 2 of the paper: no reinitialization, and branch networks rebuilt only when the structure changes |
| `main.py`, `Extended_DeepGS_0918.py` | `pipelines.run_extended_deepgs` | Denormalization of each group corrected; unused `ada` code removed. This method normalizes each group separately, so the constant of its AIC-type criterion (10^1.2) is not comparable with that of the other methods |
| `spline-sr/*`, `numerical_data_DNN_DIFF.py` | `sparse.py`, `inversion.py`, `pipelines.run_spline_sr` | Hard-coded cases and the prescribed three-term structure removed; sign constraints moved to the configuration; resuming from a checkpoint not implemented |
| `dnn-gsr/step3_poly_fit_coef.py` | `pipelines.polynomial_curve` | |

### Verification of the reimplementation

The reimplementation of each method was verified as follows:

| Check | Status |
|---|---|
| The derivatives K′ and D′ and the soil water diffusivity D agree with numerical differentiation | Passed |
| DNN-GSR, candidate library from finite differences of the loam simulation: selects θ_z, θ_zz and θ_z² | Passed |
| Spline-SR, 14-term candidate library from finite differences of the same simulation: selects the same three terms | Passed |
| Extended-DeepGS regression, candidate libraries of the same simulation from finite differences and from a neural network trained with 5% noise: selects the same three terms | Passed |
| Noise experiments of DeepGS, Extended-DeepGS and Spline-SR: published recovery rates and errors | Open; requires the complete published configurations |

## Local files moved in October 2026

On 31 October 2026, research data, run outputs, old reports and packages were moved from the repository root into `intermediate/`, which Git ignores. This concerns only the author's computer.

- `intermediate/layout_migration_20261031.json` lists the old and new path of every file with its hash.
- The original data folder is in `intermediate/data/`, with its own README and manifest.
- Saved runs, reports and packages were not edited. They may still name the old `data/`, `runs/` or `dist/` folders; look up the new location in the list above.
- A benchmark run resumes only when its source and configuration match, so moved results are records. Use a new output folder to run them again.
- Candidate libraries stored in `intermediate/diag/` before the move contain no time coordinate. It is reconstructed from the script that generated them and verified against the number of rows and the depths.

## Development phases

| Phase | Result |
|---|---|
| P0, P1 | Two-stage configuration with strict validation, units and coordinates, three selectors, fixed term order |
| P2 | Coefficient inversion with fixed structure, using neural networks and sign-constrained polynomials; additive and fusion networks for heterogeneous soils |
| P3 | Coefficient inversion with differentiable cubic B-splines |
| P4 | Common Python and command-line interface, configuration templates, loading of trained models |
| P5 | Full regression tests, packaging, MIT license, citation and CI |

Design notes are kept locally in `intermediate/planning/`, and early diagnostics, including failed cases, in `intermediate/history/validation_20261031.md`.

## Checks by version

The status of the current version is given in [verification and validation](release_validation.md). Skipped tests require research data that are not distributed.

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

Added `discover` for NumPy arrays, joint structure selection from several rainfall scenarios, and the neural operator. Existing two-stage configurations give the same results as before.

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
| Identical small cases with `deepgs` 0.2.0 and `soilwadi` 0.3.0: homogeneous and heterogeneous coefficient inversion, neural operator | Selected terms and all compared values identical |
| Models saved by `deepgs` 0.2.0, loaded with `soilwadi` 0.3.0 | Same predictions |
| `deepgs` 0.2.1 after an upgrade from 0.2.0: imports, submodules and commands | Work, with a reminder to switch |
| Front-page example and command line from an empty folder | Passed |
