<h1><img align="left" height="171" src="https://raw.githubusercontent.com/WenxSong/SoilWaDi/main/docs/images/logo.png" alt="">SoilWaDi<br><sub><sub>Soil Water Discovery, from data to models to prediction</sub></sub><br><sub><sub><a href="https://github.com/WenxSong/SoilWaDi#install">Install</a> × <a href="https://github.com/WenxSong/SoilWaDi/tree/main/examples">Examples</a> × <a href="https://github.com/WenxSong/SoilWaDi/blob/main/docs/operator_guide.md">Operator guide</a> × <a href="https://github.com/WenxSong/SoilWaDi#references">Papers</a></sub></sub><br><sub><a href="https://pypi.org/project/soilwadi/"><img src="https://img.shields.io/pypi/v/soilwadi?color=0A7BBB" alt="PyPI version"></a> <a href="https://pypi.org/project/soilwadi/"><img src="https://img.shields.io/badge/python-3.10%2B-0A7BBB" alt="Python 3.10 or later"></a> <a href="https://github.com/WenxSong/SoilWaDi/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E8B3D" alt="MIT license"></a></sub></h1>

<br>
<br>

SoilWaDi (Soil Water Discovery) identifies the governing equation of soil water flow from observations of volumetric water content and uses it for prediction. It integrates four published methods, DNN-GSR, DeepGS, Extended-DeepGS and Spline-SR, in one PyTorch package.

<br>

![From observations of water content to the governing equation and to prediction](https://raw.githubusercontent.com/WenxSong/SoilWaDi/main/docs/images/workflow.png)

*Schematic of the workflow for a homogeneous soil. θ is the volumetric water content, z the depth and t the time; the subscripts z and t denote partial derivatives, and f₁, f₂ and f₃ are the coefficient functions. Circles: discrete initial estimates from structure selection. Lines: continuous functions from coefficient inversion.*

<br>

The workflow has two stages and an optional third:

1. **Structure selection.** Sparse regression selects the terms of the governing equation from a library of candidate terms.
2. **Coefficient inversion.** With the equation structure fixed, a physics-informed neural network (PINN) estimates each coefficient as a continuous function of water content.
3. **Prediction under new rainfall.** A neural operator, trained on many rainfall scenarios of one soil column and constrained by the selected equation, predicts water content under new rainfall ([Song et al., 2027](https://doi.org/10.1016/j.advwatres.2026.105589)). It applies to that column only and has so far been evaluated on simulated data; see the [operator guide](https://github.com/WenxSong/SoilWaDi/blob/main/docs/operator_guide.md).

Supported combinations for the first two stages:

| Structure selector | Soil | Coefficient representation |
|---|---|---|
| `group` | Homogeneous | `network`, `polynomial`, `bspline` |
| `spline` | Homogeneous | `network`, `polynomial`, `bspline` |
| `spatial_group` | Heterogeneous | `network` |

`polynomial` requires the sign of each coefficient function to be specified, and `bspline` is experimental.

<br>

## Install

```bash
pip install soilwadi
```

Python 3.10 or newer is required. PyTorch is installed automatically; for training on a GPU, first install the build for your system from [pytorch.org](https://pytorch.org/get-started/locally/).

<br>

## Quick start

Provide the observations as NumPy arrays: times in days, depths in metres (positive downward) and volumetric water content as a fraction (m³ m⁻³) with shape `(n_times, n_depths)`.

```python
import numpy as np
import soilwadi

# A synthetic profile that satisfies theta_t = 0.002 * theta_zz
times = np.linspace(0, 1, 120)
depths = np.linspace(0.05, 0.25, 21)
t, z = np.meshgrid(times, depths, indexing="ij")
k = np.pi / 0.2
theta = (0.25 + 0.02 * np.exp(-0.002 * k**2 * t) * np.sin(k * (z - 0.05))
         + 0.01 * np.exp(-0.008 * k**2 * t) * np.sin(2 * k * (z - 0.05)))

result = soilwadi.discover(times, depths, theta, differentiation="fd", invert=False)
print(result.equation)                      # theta_t = f[theta_zz] * (theta_zz)
print(np.median(result.coarse["theta_zz"])) # about 0.002
```

This example takes a few seconds. It selects the equation structure and returns an initial estimate of each coefficient function.

**Coefficient inversion.** Omit `invert=False` to train a PINN with the selected structure. The default 20,000 training steps took about half an hour for this example on a desktop CPU, and the estimated coefficient was within about 5% of the true value, 0.002, over most of the observed range of water content.

```python
result = soilwadi.discover(times, depths, theta, differentiation="fd")
result.coefficients(np.linspace(0.255, 0.275, 50)) # {"theta_zz": array(...)}
result.predict(z=[0.10, 0.15], t=0.5)              # reconstructed water content
result.save("my_result")
```

The observations constrain the coefficient functions only within the observed range of water content. SoilWaDi issues a warning when they are evaluated outside it.

**Noisy or unevenly spaced observations.** Omit `differentiation="fd"`, which selects finite differences. A neural network then reconstructs the water-content field, and the derivatives follow from automatic differentiation.

**Heterogeneous soil.** Set `soil="heterogeneous"`. The coefficient functions then depend on both water content and depth, for example `result.coefficients(0.25, z=0.10)`.

A short record may not cover enough wetting and drying to identify every term. All options are documented in `help(soilwadi.discover)`.

<br>

## Configuration files and the command line

A configuration file documents every setting of a run. The examples below use files from the [repository](https://github.com/WenxSong/SoilWaDi):

```bash
git clone https://github.com/WenxSong/SoilWaDi
cd SoilWaDi
pip install -e .
soilwadi run configs/demo.yaml --device cpu
```

Results are written to `intermediate/runs/demo/`, where `summary.json` gives the overview. The output folder of a run must be empty. This demonstration verifies the installation and does not assess accuracy.

### Use your own data

Datasets are stored in `data/synthetic/<case>/` or `data/real/<case>/`. Each case consists of an observations file and `metadata.yaml`, both in the standard [data format](https://github.com/WenxSong/SoilWaDi/blob/main/docs/data_format.md).

| NPZ array | Shape | Unit |
|---|---|---|
| `times` | `(nt,)` | d |
| `depths` | `(nz,)` | m, positive downward |
| `theta` | `(nt, nz)` | m³ m⁻³, volumetric water content |

Validate a dataset before training:

```bash
soilwadi validate-data data/synthetic/heat_demo
```

Create a configuration and set its `data.path` to your observations file before running it:

```bash
soilwadi methods
soilwadi init --selector spline --coefficient-form bspline --output configs/my_case.yaml
soilwadi run configs/my_case.yaml --device cpu
```

<br>

## Repository layout

| Path | Contents |
|---|---|
| `src/soilwadi/` | Package code and configuration templates |
| `configs/` | Runnable example configurations |
| `data/` | Synthetic demonstration datasets and a template for observations |
| `examples/` | Generators of the demonstration datasets and a converter for soil-column records |
| `benchmarks/` | [Diagnostic and evaluation scripts](https://github.com/WenxSong/SoilWaDi/blob/main/benchmarks/README.md) |
| `tests/` | Test suite (`pip install -e ".[dev]"`, then `pytest`) |
| `docs/` | Documents listed below |

<br>

## Documentation

| Topic | Document |
|---|---|
| Configuration, outputs and Python interface | [User guide](https://github.com/WenxSong/SoilWaDi/blob/main/docs/two_stage_guide.md) |
| Prediction under new rainfall | [Operator guide](https://github.com/WenxSong/SoilWaDi/blob/main/docs/operator_guide.md) |
| Dataset preparation | [Data format](https://github.com/WenxSong/SoilWaDi/blob/main/docs/data_format.md) |
| Theory of the four methods | [Methods](https://github.com/WenxSong/SoilWaDi/blob/main/docs/algorithm_overview.md) |
| Verification and open questions | [Verification](https://github.com/WenxSong/SoilWaDi/blob/main/docs/release_validation.md) |
| Former names, migration from `deepgs`, original code | [Project history](https://github.com/WenxSong/SoilWaDi/blob/main/docs/history.md) |

For maintainers: [folders](https://github.com/WenxSong/SoilWaDi/blob/main/docs/directory_layout.md), [research data](https://github.com/WenxSong/SoilWaDi/blob/main/docs/data_provenance.md), [release checklist](https://github.com/WenxSong/SoilWaDi/blob/main/docs/release_checklist.md) and [publishing](https://github.com/WenxSong/SoilWaDi/blob/main/docs/github_update.md).

<br>

## License and citation

Code is licensed under [MIT](https://github.com/WenxSong/SoilWaDi/blob/main/LICENSE). The demonstration datasets are included, whereas the research data are [not distributed](https://github.com/WenxSong/SoilWaDi/blob/main/docs/data_provenance.md).

Please cite the papers that describe the methods you use. They are listed below and linked to the components of SoilWaDi in the [methods document](https://github.com/WenxSong/SoilWaDi/blob/main/docs/algorithm_overview.md) and [CITATION.cff](https://github.com/WenxSong/SoilWaDi/blob/main/CITATION.cff).

<br>

## References

1. Song, W., Shi, L., Wang, L., Wang, Y., & Hu, X. (2022). Data-driven discovery of soil moisture flow governing equation: A sparse regression framework. *Water Resources Research, 58*(8), e2022WR031926. [https://doi.org/10.1029/2022WR031926](https://doi.org/10.1029/2022WR031926)

2. Song, W., Shi, L., Hu, X., Wang, Y., & Wang, L. (2023). Reconstructing the unsaturated flow equation from sparse and noisy data: Leveraging the synergy of group sparsity and physics-informed deep learning. *Water Resources Research, 59*(5), e2022WR034122. [https://doi.org/10.1029/2022WR034122](https://doi.org/10.1029/2022WR034122)

3. Song, W., Shi, L., He, L., Zha, Y., Hu, X., Rahmati, M., & Vereecken, H. (2025). Deep learning identification of the governing equation for water flow in heterogeneous soils from data. *Water Resources Research, 61*(3), e2024WR037786. [https://doi.org/10.1029/2024WR037786](https://doi.org/10.1029/2024WR037786)

4. Song, W., Shi, L., Wang, Y., He, L., Rahmati, M., & Vereecken, H. (2026). From soil moisture observations to governing flow equations: What data-driven equation discovery reveals. *Water Resources Research*, e2026WR045026. [https://doi.org/10.1029/2026WR045026](https://doi.org/10.1029/2026WR045026)

5. Song, W., Shi, L., He, L., Rahmati, M., & Vereecken, H. (2027). Learning neural operators for soil moisture dynamics with data-identified equation constraints. *Advances in Water Resources, 219*, 105589. [https://doi.org/10.1016/j.advwatres.2026.105589](https://doi.org/10.1016/j.advwatres.2026.105589)
