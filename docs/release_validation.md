# Verification and validation

This document distinguishes software verification, which shows that the code performs the intended computations, from scientific validation, which assesses the accuracy of the identified equations and predictions. Automated tests cover the verification. The validation is still incomplete.

## Software verification

Version 0.3.0:

| Check | Result |
|---|---|
| Complete test suite on the author's computer, with research data | 352 passed |
| Test suite with the installed package in a new environment (Windows, CPU) | 327 passed, 25 skipped because they require research data |
| Front-page example and command line from an empty folder | Passed |
| Linux, CPU | Tested automatically on the [Actions page](https://github.com/WenxSong/SoilWaDi/actions) |

macOS has not been tested. Results for earlier versions are in the [project history](history.md#checks-by-version).

| Component | Scope of the tests |
|---|---|
| Workflow | All seven combinations of selector and coefficient representation complete structure selection, coefficient inversion, saving and reloading of the model |
| Soil hydraulic functions | The derivatives of hydraulic conductivity K and soil water diffusivity D agree with numerical differentiation |
| B-splines | Values and derivatives agree with SciPy; reference functions are recovered |
| Coefficient inversion | Constant term and fourth-order derivatives, missing sign constraints, and retention of the selected structure after a failed inversion |
| Unsuccessful selection | Empty structures and error–complexity curves without a knee point are reported |
| Numerical precision | The coefficient functions can be evaluated at every predicted water content, including the limits of the domain |
| Input and output | Units, coordinates, invalid settings, relative paths, protection of existing results |

These tests use small cases and short training. They verify the implementation and do not quantify the accuracy of a fully trained model.

## Scientific validation

- **Prediction under new rainfall.** The neural operator was evaluated on two simulated columns with 60 new scenarios, according to criteria fixed in advance. See the [results](operator_guide.md#test-results).
- **Recovery of a reference equation.** For candidate libraries computed by finite differences from a loam simulation, all three selectors identify θ_z, θ_zz and θ_z², the terms of the Richards equation.
- **Published accuracy.** The accuracies reported in the four papers were obtained with the original code. They have not all been reproduced with SoilWaDi; the original code is listed in the [project history](history.md#from-the-original-code-to-this-package).

## Not yet tested

- Structure selection and coefficient inversion with full training over many random seeds and noise levels.
- Comparison of the `additive` and `fusion` architectures for heterogeneous soil with identical data and training.
- Comparison of the `network`, `polynomial` and `bspline` representations on cases that were not used for development.
- Prediction at depths without sensors and under new rainfall for measured soil columns.
- The heterogeneous reference case below 0.25 m, where one value of the saturated hydraulic conductivity is [probably missing](data_provenance.md#known-issues-in-the-heterogeneous-case).

The following features are not implemented: bivariate splines of θ and z, smoothness or monotonicity constraints on B-splines, the constraint f₃ = df₂/dθ, and initialization of the inversion from a previously trained field network.
