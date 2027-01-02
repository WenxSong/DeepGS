# What has been verified

This page separates two questions: does the software do what it says, and are its results scientifically accurate? The first is covered by tests. The second is only partly answered.

## Software

Version 0.3.0:

| Check | Result |
|---|---|
| Full test suite on the author's computer, with research data | 352 passed |
| Test suite with the installed package in a new environment (Windows, CPU) | 327 passed, 25 skipped because they need research data |
| Front-page example and command line from an empty folder | Passed |
| Linux, CPU | Tested automatically on the [Actions page](https://github.com/WenxSong/SoilWaDi/actions) |

macOS has not been tested. Results for earlier versions are in the [project history](history.md#checks-by-version).

| Part | What the tests cover |
|---|---|
| Combinations | All seven combinations of selector and coefficient representation select a structure, run the inversion, and save and reload the model |
| Derivatives and soil functions | K, D and their derivatives agree with numerical differentiation |
| B-splines | Values and derivatives agree with SciPy; known curves are recovered |
| Inversion | Constant and fourth-order terms, missing signs, and a failed inversion that keeps the selected structure |
| No result | Empty structures and curves without a knee are reported, not hidden |
| Numerical precision | Coefficients can be evaluated at every predicted water content, also at the edge of the range |
| Input and output | Units, coordinates, wrong settings, relative paths, protection of existing results |

These tests use small cases and short training. They show that the parts work together, not that a full training is accurate.

## Scientific results

- **New rainfall.** The operator was tested on two simulated columns with 60 new scenarios, under rules fixed beforehand. See the [results](operator_guide.md#test-results).
- **Known equation.** On finite-difference libraries of a loam simulation, all three selectors find θ_z, θ_zz and θ_z².
- **Published accuracy.** The papers report their own results with their own code. SoilWaDi does not claim to reproduce all of them; the original code is listed in the [project history](history.md#from-the-original-code-to-this-package).

## Not yet tested

- Selection and inversion with full training over many independent seeds and noise levels.
- `additive` against `fusion` for heterogeneous soil, with the same data and training.
- `network`, `polynomial` and `bspline` against each other on independent cases.
- Prediction at held-out depths or under new rainfall for observed, not simulated, columns.
- The heterogeneous reference below 0.25 m, where one conductivity value is [probably missing](data_provenance.md#known-issues-in-the-heterogeneous-case).

Not available: two-dimensional splines for θ and z, smoothness or monotonicity constraints on B-splines, the constraint f₃ = df₂/dθ, and starting the inversion from a trained field.
