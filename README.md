<h1><img align="left" height="171" src="https://raw.githubusercontent.com/WenxSong/SoilWaDi/main/docs/images/logo.png" alt="">SoilWaDi<br><sub><sub>Soil Water Discovery, from data to models to prediction</sub></sub><br><sub><sub><a href="https://github.com/WenxSong/SoilWaDi#install">Install</a> × <a href="https://github.com/WenxSong/SoilWaDi/tree/main/examples">Examples</a> × <a href="https://github.com/WenxSong/SoilWaDi/blob/main/docs/operator_guide.md">Operator guide</a> × <a href="https://github.com/WenxSong/SoilWaDi#references">Papers</a></sub></sub><br><sub><a href="https://pypi.org/project/soilwadi/"><img src="https://img.shields.io/pypi/v/soilwadi?color=0A7BBB" alt="PyPI version"></a> <a href="https://pypi.org/project/soilwadi/"><img src="https://img.shields.io/badge/python-3.10%2B-0A7BBB" alt="Python 3.10 or later"></a> <a href="https://github.com/WenxSong/SoilWaDi/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-2E8B3D" alt="MIT license"></a></sub></h1>

SoilWaDi (Soil Water Discovery) finds soil water flow equations in water-content observations and uses them for prediction. It brings four published methods, DNN-GSR, DeepGS, Extended-DeepGS and Spline-SR, together in one PyTorch package.

Up to version 0.2.0 the package was called DeepGS Toolkit (`deepgs`). DeepGS now refers only to the published method; see [moving from `deepgs`](https://github.com/WenxSong/SoilWaDi#moving-from-deepgs).

**Water-content observations → sparse structure selection → fixed-structure PINN coefficient inversion.**

| Structure selector | Soil | Coefficient representations |
|---|---|---|
| `group` | Homogeneous | `network`, `polynomial`, `bspline` |
| `spline` | Homogeneous | `network`, `polynomial`, `bspline` |
| `spatial_group` | Heterogeneous | `network` |

With many rainfall scenarios of one column, SoilWaDi can also train an operator that predicts water content under new rainfall, constrained by the selected equation. This covers new rainfall on the same column, not other sites, and has so far been tested on simulated data only. See [predicting new rainfall](https://github.com/WenxSong/SoilWaDi/blob/main/docs/operator_guide.md).

The selected terms stay fixed during inversion. Polynomial inversion requires explicit coefficient signs, and B-spline inversion is an experimental option.

## Install

```bash
pip install soilwadi
```

Python 3.10 or newer is required. PyTorch is installed automatically; for GPU training, first install the build for your system from [pytorch.org](https://pytorch.org/get-started/locally/).

### Moving from `deepgs`

Replace `deepgs` with `soilwadi` in the install command, in imports and on the command line. Functions, configuration files and saved models are unchanged. In particular, `pipeline: deepgs` in a legacy configuration names the published method and stays as it is.

## Quick start

Pass your observations as NumPy arrays: times in days, depths in metres (positive downward) and water content as a fraction with shape `(n_times, n_depths)`.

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

This takes a few seconds. It selects the terms of the equation and gives a first estimate of each coefficient.

**Continuous coefficients.** Leave out `invert=False` to train a physics-informed network for the selected equation. The default 20,000 steps took about half an hour for this example on a desktop CPU, and the coefficient was within about 5% of 0.002 over most of the observed range.

```python
result = soilwadi.discover(times, depths, theta, differentiation="fd")
result.coefficients(np.linspace(0.255, 0.275, 50)) # {"theta_zz": array(...)}
result.predict(z=[0.10, 0.15], t=0.5)              # reconstructed water content
result.save("my_result")
```

Coefficients are reliable only at water contents that were actually observed; the tool warns when you ask for others.

**Noisy or unevenly spaced data.** Leave out `differentiation="fd"`; a network is then fitted before differentiating.

**Heterogeneous soil.** Add `soil="heterogeneous"`; coefficients then depend on depth as well, for example `result.coefficients(0.25, z=0.10)`.

One short record may not contain enough wetting and drying to show every term. All options are listed by `help(soilwadi.discover)`.

## Configuration files and the command line

Configuration files keep a full record of each run. The examples below use files from the [repository](https://github.com/WenxSong/SoilWaDi):

```bash
git clone https://github.com/WenxSong/SoilWaDi
cd SoilWaDi
pip install -e .
soilwadi run configs/demo.yaml --device cpu
```

Results are saved to `intermediate/runs/demo/`; start with `summary.json`. The output folder of a run must be empty. This demo only checks that the tool runs.

### Use your own data

Datasets live in `data/synthetic/<case>/` or `data/real/<case>/`. Each case contains an observations file and `metadata.yaml`, following one [data format](https://github.com/WenxSong/SoilWaDi/blob/main/docs/data_format.md).

| NPZ array | Shape | Default unit |
|---|---|---|
| `times` | `(nt,)` | Days |
| `depths` | `(nz,)` | Metres, positive downward |
| `theta` | `(nt, nz)` | Volumetric water-content fraction |

Check a dataset before training:

```bash
soilwadi validate-data data/synthetic/heat_demo
```

Create a configuration, then replace its `data.path` with your observations file:

```bash
soilwadi methods
soilwadi init --selector spline --coefficient-form bspline --output configs/my_case.yaml
soilwadi run configs/my_case.yaml --device cpu
```

## Repository layout

| Path | Contents |
|---|---|
| `src/soilwadi/` | Package code and configuration templates |
| `configs/` | Runnable example configurations |
| `data/` | Dataset format notes, synthetic demonstration, real-data template |
| `examples/` | Demonstration data generator and soil-column converter |
| `benchmarks/` | [Diagnostic and evaluation scripts](https://github.com/WenxSong/SoilWaDi/blob/main/benchmarks/README.md) |
| `tests/` | Test suite (`pip install -e ".[dev]"`, then `pytest`) |
| `docs/` | Guides and records listed below |

## Documentation

| Topic | Document |
|---|---|
| Configuration, outputs and Python API | [User guide](https://github.com/WenxSong/SoilWaDi/blob/main/docs/two_stage_guide.md) |
| Predicting new rainfall with an operator | [Operator guide](https://github.com/WenxSong/SoilWaDi/blob/main/docs/operator_guide.md) |
| Synthetic and real dataset format | [Data format](https://github.com/WenxSong/SoilWaDi/blob/main/docs/data_format.md) |
| Methods and publication references | [Algorithm overview](https://github.com/WenxSong/SoilWaDi/blob/main/docs/algorithm_overview.md) |
| What has and has not been verified | [Release validation](https://github.com/WenxSong/SoilWaDi/blob/main/docs/release_validation.md) |
| Source and licensing of research data | [Data provenance](https://github.com/WenxSong/SoilWaDi/blob/main/docs/data_provenance.md) |
| Folders and the local archive | [Directory layout](https://github.com/WenxSong/SoilWaDi/blob/main/docs/directory_layout.md) |
| Release status and remaining work | [Release checklist](https://github.com/WenxSong/SoilWaDi/blob/main/docs/release_checklist.md) |
| Publishing to GitHub | [GitHub update](https://github.com/WenxSong/SoilWaDi/blob/main/docs/github_update.md) |

The original DNN-GSR code is preserved in [the previous repository revision](https://github.com/WenxSong/SoilWaDi/tree/32058cc16ae3493598d7a775f75d8b390eda4c01). New combinations of methods do not imply reproduction of all published accuracy results.

## License and citation

Code is licensed under [MIT](https://github.com/WenxSong/SoilWaDi/blob/main/LICENSE). The independent synthetic demonstration and real-data templates are included. Original research data and intermediate files stay local, and six standardized soil-column cases are also kept out of public packages while their redistribution terms remain unset.

Please cite the publications corresponding to the components you use; see the [algorithm overview](https://github.com/WenxSong/SoilWaDi/blob/main/docs/algorithm_overview.md) and [CITATION.cff](https://github.com/WenxSong/SoilWaDi/blob/main/CITATION.cff).

## References

1. Song, W., Shi, L., Wang, L., Wang, Y., & Hu, X. (2022). Data-driven discovery of soil moisture flow governing equation: A sparse regression framework. *Water Resources Research, 58*(8), e2022WR031926. [https://doi.org/10.1029/2022WR031926](https://doi.org/10.1029/2022WR031926)

2. Song, W., Shi, L., Hu, X., Wang, Y., & Wang, L. (2023). Reconstructing the unsaturated flow equation from sparse and noisy data: Leveraging the synergy of group sparsity and physics-informed deep learning. *Water Resources Research, 59*(5), e2022WR034122. [https://doi.org/10.1029/2022WR034122](https://doi.org/10.1029/2022WR034122)

3. Song, W., Shi, L., He, L., Zha, Y., Hu, X., Rahmati, M., & Vereecken, H. (2025). Deep learning identification of the governing equation for water flow in heterogeneous soils from data. *Water Resources Research, 61*(3), e2024WR037786. [https://doi.org/10.1029/2024WR037786](https://doi.org/10.1029/2024WR037786)

4. Song, W., Shi, L., Wang, Y., He, L., Rahmati, M., & Vereecken, H. (2026). From soil moisture observations to governing flow equations: What data-driven equation discovery reveals. *Water Resources Research*, e2026WR045026. [https://doi.org/10.1029/2026WR045026](https://doi.org/10.1029/2026WR045026)
