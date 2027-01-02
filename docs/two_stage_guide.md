# User guide

SoilWaDi finds an equation for soil water flow in two stages. This guide covers the configuration, the command line, the outputs and the Python functions. Related documents: [data format](data_format.md), [how the methods work](algorithm_overview.md), and the [operator guide](operator_guide.md) for predicting new rainfall.

![The two stages: selecting the terms, then determining their coefficients](images/two_stages.png)

*Stage 1 chooses a few terms from a library of candidates. Stage 2 keeps those terms and trains two networks together, one for the water content and one for the coefficients.*

The terms and their order never change during stage 2. Each stage has its own field network, because the library in stage 1 may be averaged over several networks.

## 1. Choose the components

```bash
soilwadi methods
```

| Structure selector | Soil | Coefficient representations |
|---|---|---|
| `group` | homogeneous | `network`, `polynomial`, `bspline` |
| `spline` | homogeneous | `network`, `polynomial`, `bspline` |
| `spatial_group` | heterogeneous | `network` |

**Selector** (stage 1)

- `group` sorts the samples into narrow ranges of water content and estimates separate coefficients in each.
- `spline` describes each coefficient by one smooth curve over all water contents.
- `spatial_group` groups by depth first, then by water content.

**Coefficient representation** (stage 2)

| Representation | How it is trained | Settings |
|---|---|---|
| `network` | Adam updates the field and the coefficients together | `hidden_sizes` |
| `polynomial` | Nonnegative cubic polynomial, solved by bounded least squares at every step; Adam updates the field | `degree=3`, `signs` |
| `bspline` (experimental) | Adam updates the field and the spline together | `degree=3`, number of internal knots |

- `polynomial` needs the sign of every selected term. The template contains the signs expected from the Richards equation: `theta_z=-1`, `theta_zz=1`, `theta_z^2=1`. They do not influence which terms are selected. If a selected term has no sign, the inversion stops with `blocked_missing_prior`, the run is marked `incomplete` and the selected structure is kept.
- For heterogeneous soil, `architecture: additive` (the default) represents a(θ)+b(z), and `architecture: fusion` allows θ and z to interact. The accuracy of `fusion` has not been evaluated.
- The `spline` selector and the `bspline` representation are independent and share no settings.
- Smoothness, monotonicity and the relation f₃ = df₂/dθ are not imposed.

## 2. Write a configuration

```bash
soilwadi init --selector spline --coefficient-form bspline --budget quickstart --output config.yaml
soilwadi init --selector group --selection-only --output selection.yaml
```

Then replace `data.path: YOUR_DATA.npz` with your own file. `init` works in any folder, never overwrites a configuration and does not create data. The selector sets the soil type.

| Budget | Steps before selection / during inversion | Use |
|---|---|---|
| `quickstart` | 20 / 20, small networks | Check that everything runs |
| `full` | 20,000 / 20,000 | Starting point for real work; check convergence yourself |

| Section | Contents |
|---|---|
| `problem` | Homogeneous or heterogeneous soil |
| `data` | File, format, units, observation depths, added noise |
| `preprocess` | Differentiation by finite differences (`fd`) or networks (`dnn`), with network settings and seeds |
| `library` | Candidate terms and sampling grid |
| `structure` | Selector, grouping and scoring |
| `inversion` | Coefficient representation, field network, θ range and training budget |
| `runtime` | Device; whether to save the candidate library |

To try a complete configuration, run `configs/demo.yaml` from the repository. It reads `data/synthetic/heat_demo/`, a manufactured profile that satisfies θ_t = 0.002 θ_zz. It checks the workflow and is not a test on the Richards equation.

## 3. Prepare the data

The standard file is an NPZ with `times (nt,)`, `depths (nz,)` and `theta (nt,nz)`; see the [data format](data_format.md). Check a dataset folder with `soilwadi validate-data FOLDER`, then point `data.path` to the observations file inside it.

| `data.format` | How it is read |
|---|---|
| `npz` | `times`, `depths`, `theta` |
| `csv` | A `time` column in days and one column per depth, such as `0.05m`. Without a `time` column, set `data.depths` and `data.minutes_per_row` |
| `txt` | First column is time; the others are equally spaced depths from 0 to `data.depth_max` |

**Requirements**

- At least two times and two depths, both strictly increasing, with depth positive downward.
- A complete table: no missing values, and θ within [0,1] after unit conversion.
- Finite differences also need at least five equally spaced depths. Missing depths are not interpolated.

**Units**

- NPZ and TXT accept day, hour, minute or second, and m, cm or mm. CSV always uses days and metres. Water content can be a fraction or a percentage.
- Everything is converted to days, metres and fractions first. Depth selection, resampling and added noise come after that.
- `data.depths` and `data.depth_max` use the unit of the input file. `library.depth_min` and `library.depth_max` are in metres.

**Paths.** Relative data paths start from the folder of the configuration file, or from the working directory if the configuration is a Python dictionary. Output paths start from the working directory.

## 4. Run

```bash
soilwadi run config.yaml --device cpu --output intermediate/runs/experiment_01
```

The output folder must be empty. The device can be `cpu`, `cuda`, `cuda:0` and so on, or `auto` in the configuration; `--device` takes priority.

**Range of water content.** Coefficients are defined on the observed range of θ plus a small margin, or on a range you set that contains all observations. Asking for a coefficient outside this range raises an error.

**Comparing representations.** With the same field settings and seed, all representations start from the same field network and use the same collocation points. Equal numbers of steps do not mean equal cost, because `polynomial` also solves a least-squares problem at every step.

## 5. Outputs

```text
run/
├── config.yaml
├── manifest.json
├── summary.json                     # start here
├── selection/
│   ├── structure.json
│   ├── coarse_coefficients.npz
│   └── library.npz                  # only with save_library: true
└── inversion/                       # only if the inversion finished
    ├── coefficients.npz
    ├── fields.npz
    ├── history.json
    └── model.pt
```

| File | Contents |
|---|---|
| `summary.json` | Selected terms, equation and the status of each stage. Error measures are `unavailable` unless you give a reference |
| `manifest.json` | Configuration, units, seeds, file hashes, timings and status |
| `coarse_coefficients.npz` | First estimates from stage 1, one row per term |
| `coefficients.npz`, homogeneous | `theta_grid` and `curves` with shape `(n_terms,n_theta)` |
| `coefficients.npz`, heterogeneous | Coefficients at pairs of θ and z along the reconstructed field, `(n_terms,n_points)`; not a complete θ–z surface |
| `fields.npz` | `theta` and `observed_theta` with shape `(nt,nz)`, `times`, `depths` |

**Read the status first.** A finished run does not mean that the inversion succeeded or that the equation is correct. If no structure is found, the inversion is skipped and the status says why. If training fails, the results of stage 1 are kept.

## 6. Python

For arrays in memory, `discover` runs both stages without a configuration file and writes nothing until you call `result.save(folder)`:

```python
result = soilwadi.discover(times, depths, theta)
```

Its `settings` argument accepts the sections `preprocess`, `library`, `structure` and `inversion` from Section 2. All options are listed by `help(soilwadi.discover)`.

With a configuration file, use `run`:

```python
import soilwadi

result = soilwadi.run("config.yaml", device="cpu", output="intermediate/runs/python_case")
print(result.selection.terms)
print(result.inversion.status)
```

If the inversion status is `completed`, load the model again at any time:

```python
import numpy as np
import soilwadi

model = soilwadi.load_model("intermediate/runs/python_case/inversion/model.pt", device="cpu")
low, high = model.coefficients.spec["theta_bounds"]
theta = np.linspace(low, high, 100)
values = model.evaluate_coefficients(theta)  # (100,n_terms), ordered as model.terms
prediction = model.predict(z=[0.05, 0.10, 0.15], t=0.5)
```

- Heterogeneous models also take depth: `model.evaluate_coefficients(theta, z=0.15)` returns one row per pair of θ and z.
- `predict(z,t)` accepts single values or arrays and returns their common shape. Outside the observed depths and times it extrapolates without a warning.
- Training cannot be resumed from a saved model.

**Running one stage at a time.** `select` needs a candidate library and `invert` needs observations in days, metres and fractions:

```python
from soilwadi.contracts import LibraryArtifact

library = LibraryArtifact.create(candidate_library)  # includes per-row depth/time
selected = soilwadi.select(library, structure_config, soil="homogeneous")
inverted = soilwadi.invert(observations, selected, inversion_config,
                           soil="homogeneous", device="cpu")
```

You can also give `invert` your own terms, such as `["theta_z", "theta_zz", "theta_z^2"]`. The result is then marked as supplied, because the terms were not discovered from the data.

---

The sequences of steps used in the four papers, including the alternating training of DeepGS, run with a separate command described in the [project history](history.md#running-the-published-pipelines).
