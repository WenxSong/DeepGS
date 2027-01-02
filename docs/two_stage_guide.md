# User guide

SoilWaDi identifies the governing equation of soil water flow in two stages, structure selection and coefficient inversion. This guide describes the configuration, the command line, the outputs and the Python interface. Related documents are the [data format](data_format.md), the [methods](algorithm_overview.md), which also define the terminology, and the [operator guide](operator_guide.md) for prediction under new rainfall.

![The two stages: structure selection and coefficient inversion](images/two_stages.png)

*Schematic for a homogeneous soil. Stage 1 selects the terms of the governing equation from a candidate library; the filled circle marks the number of terms chosen by the selection criterion. Stage 2 keeps this structure fixed and jointly trains two neural networks, one for the water-content field θ and one for the coefficient functions f₁, f₂ and f₃, by minimizing the equation residual and the misfit to the observations θ<sub>obs</sub>.*

The selected terms and their order remain unchanged during stage 2. Each stage trains its own field network, because the candidate library in stage 1 may be averaged over an ensemble of networks.

## 1. Select the components

```bash
soilwadi methods
```

| Structure selector | Soil | Coefficient representation |
|---|---|---|
| `group` | homogeneous | `network`, `polynomial`, `bspline` |
| `spline` | homogeneous | `network`, `polynomial`, `bspline` |
| `spatial_group` | heterogeneous | `network` |

**Structure selector** (stage 1)

- `group` applies group sparse regression. The samples are divided into narrow intervals of water content, and the coefficients are estimated separately in each interval.
- `spline` represents each coefficient function by one cubic B-spline over the whole range of water content and removes terms by backward elimination.
- `spatial_group` applies group sparse regression to samples grouped by depth and then by water content.

**Coefficient representation** (stage 2)

| Representation | Optimization | Settings |
|---|---|---|
| `network` | Adam updates the field network and the coefficient networks jointly | `hidden_sizes` |
| `polynomial` | The parameters of a sign-constrained cubic polynomial are solved by bounded least squares at every step; Adam updates the field network | `degree=3`, `signs` |
| `bspline` (experimental) | Adam updates the field network and the spline coefficients jointly | `degree=3`, number of internal knots |

- `polynomial` requires the sign of the coefficient function of every selected term. The template contains the signs expected from the Richards equation: `theta_z=-1`, `theta_zz=1`, `theta_z^2=1`. They have no influence on structure selection. If the sign of a selected term is not specified, the inversion stops with the status `blocked_missing_prior`, the run is marked `incomplete` and the selected structure is retained.
- For heterogeneous soil, `architecture: additive` (the default) represents coefficient functions of the additive form a(θ)+b(z), whereas `architecture: fusion` can represent an interaction between θ and z. The accuracy of `fusion` has not been evaluated.
- The `spline` selector and the `bspline` representation are separate components and share no settings.
- No constraint is imposed on smoothness or on the theoretical relation f₃ = df₂/dθ. Monotonicity follows only from the `polynomial` representation.

## 2. Write a configuration

```bash
soilwadi init --selector spline --coefficient-form bspline --budget quickstart --output config.yaml
soilwadi init --selector group --selection-only --output selection.yaml
```

Then set `data.path: YOUR_DATA.npz` to your observations file. `init` runs in any folder, never overwrites an existing configuration and does not create data. The selector determines the soil type.

| Training budget | Training steps before selection / during inversion | Purpose |
|---|---|---|
| `quickstart` | 20 / 20, small networks | Functional test of the workflow |
| `full` | 20,000 / 20,000 | Starting point for applications; convergence must be verified for each case |

| Section | Contents |
|---|---|
| `problem` | Soil type, homogeneous or heterogeneous |
| `data` | File, format, units, observation depths, synthetic noise |
| `preprocess` | Differentiation by finite differences (`fd`) or by automatic differentiation of neural networks (`dnn`), with network settings and random seeds |
| `library` | Candidate terms and sampling grid |
| `structure` | Selector, grouping and model-selection criterion |
| `inversion` | Coefficient representation, field network, range of θ and training settings |
| `runtime` | Computing device; storage of the candidate library |

`configs/demo.yaml` in the repository is a complete example. It reads `data/synthetic/heat_demo/`, a manufactured solution of the linear diffusion equation θ_t = 0.002 θ_zz. It demonstrates the workflow and does not test the identification of the Richards equation.

## 3. Prepare the data

The standard file is an NPZ with `times (nt,)`, `depths (nz,)` and `theta (nt,nz)`; see the [data format](data_format.md). Validate a dataset folder with `soilwadi validate-data FOLDER`, then set `data.path` to the observations file inside it.

| `data.format` | Interpretation of the file |
|---|---|
| `npz` | `times`, `depths`, `theta` |
| `csv` | A `time` column in days and one column per depth, such as `0.05m`. Without a `time` column, set `data.depths` and `data.minutes_per_row` |
| `txt` | The first column is time; the other columns are equally spaced depths from 0 to `data.depth_max` |

**Requirements**

- At least two times and two depths, both strictly increasing, with depth positive downward.
- A complete table without missing values, and θ within [0,1] after unit conversion.
- At least five equally spaced depths if derivatives are computed by finite differences. Missing depths are not interpolated.

**Units**

- NPZ and TXT files accept time in days, hours, minutes or seconds and depth in m, cm or mm. CSV files always use days and metres. Volumetric water content can be given as a fraction or a percentage.
- All quantities are first converted to days, metres and fractions. Depth selection, temporal resampling and the addition of synthetic noise follow.
- `data.depths` and `data.depth_max` use the unit of the input file. `library.depth_min` and `library.depth_max` are in metres.

**Paths.** Relative data paths start from the folder of the configuration file, or from the working directory if the configuration is a Python dictionary. Output paths start from the working directory.

## 4. Run

```bash
soilwadi run config.yaml --device cpu --output intermediate/runs/experiment_01
```

The output folder must be empty. The computing device can be `cpu`, `cuda` or a specific GPU such as `cuda:0`, or `auto` in the configuration; the option `--device` takes precedence.

**Domain of the coefficient functions.** The coefficient functions are defined on the observed range of θ extended by a small margin, or on a prescribed range that contains all observations. Evaluating them outside this domain raises an error.

**Comparison of representations.** With identical field settings and random seed, all representations start from the same pretrained field network and use the same collocation points. Equal numbers of training steps do not imply equal computational cost, because `polynomial` also solves a least-squares problem at every step.

## 5. Outputs

```text
run/
├── config.yaml
├── manifest.json
├── summary.json                     # overview of the results
├── selection/
│   ├── structure.json
│   ├── coarse_coefficients.npz
│   └── library.npz                  # only with save_library: true
└── inversion/                       # only if the inversion was completed
    ├── coefficients.npz
    ├── fields.npz
    ├── history.json
    └── model.pt
```

| File | Contents |
|---|---|
| `summary.json` | Selected terms, governing equation and status of each stage. Error metrics are `unavailable` unless a reference solution is provided |
| `manifest.json` | Configuration, units, random seeds, file hashes, run times and status |
| `coarse_coefficients.npz` | Initial coefficient estimates from stage 1, one row per term |
| `coefficients.npz`, homogeneous | `theta_grid` and `curves` with shape `(n_terms,n_theta)` |
| `coefficients.npz`, heterogeneous | Coefficient functions evaluated at the (θ, z) pairs of the reconstructed field, `(n_terms,n_points)`; they do not cover the complete θ–z domain |
| `fields.npz` | `theta` and `observed_theta` with shape `(nt,nz)`, `times`, `depths` |

**Status of a run.** Completion of a run does not imply a successful inversion or a correct equation, so the status should be examined first. If no structure is selected, the inversion is skipped and the status states the reason. If the training fails, the results of stage 1 are retained.

## 6. Python interface

For arrays in memory, `discover` runs both stages without a configuration file. Results are written only when `result.save(folder)` is called:

```python
result = soilwadi.discover(times, depths, theta)
```

Its `settings` argument accepts the sections `preprocess`, `library`, `structure` and `inversion` from Section 2. All options are documented in `help(soilwadi.discover)`.

With a configuration file, `run` executes the same workflow:

```python
import soilwadi

result = soilwadi.run("config.yaml", device="cpu", output="intermediate/runs/python_case")
print(result.selection.terms)
print(result.inversion.status)
```

If the status of the inversion is `completed`, the trained model can be loaded again:

```python
import numpy as np
import soilwadi

model = soilwadi.load_model("intermediate/runs/python_case/inversion/model.pt", device="cpu")
low, high = model.coefficients.spec["theta_bounds"]
theta = np.linspace(low, high, 100)
values = model.evaluate_coefficients(theta)  # (100,n_terms), ordered as model.terms
prediction = model.predict(z=[0.05, 0.10, 0.15], t=0.5)
```

- Models of heterogeneous soils also require the depth: `model.evaluate_coefficients(theta, z=0.15)` returns one row per pair of θ and z.
- `predict(z,t)` accepts scalars or arrays and returns their broadcast shape. It extrapolates without a warning outside the observed depths and times.
- Training cannot be resumed from a saved model.

**Running the stages separately.** `select` requires a candidate library, and `invert` requires observations in days, metres and fractions:

```python
from soilwadi.contracts import LibraryArtifact

library = LibraryArtifact.create(candidate_library)  # includes per-row depth/time
selected = soilwadi.select(library, structure_config, soil="homogeneous")
inverted = soilwadi.invert(observations, selected, inversion_config,
                           soil="homogeneous", device="cpu")
```

`invert` also accepts a prescribed equation structure, such as `["theta_z", "theta_zz", "theta_z^2"]`. The result is then marked as supplied, because the structure was not identified from the data.

---

The original training sequences of the four papers, including the alternating training of DeepGS, are available through a separate command described in the [project history](history.md#running-the-published-pipelines).
