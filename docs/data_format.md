# Standard data format

Every dataset, simulated or measured, is a folder with two files: the observations and their metadata.

```text
<dataset>/
├── metadata.yaml
└── observations.npz          # or observations.csv
```

![Layout of the observations: rows are times and columns are depths](images/data_layout.png)

*Depth is positive downward. Each column of `theta` corresponds to one sensor depth and each row to one observation time.*

## Observations file

### NPZ

| Array | Shape | Units and conventions |
|---|---|---|
| `times` | `(nt,)` | Elapsed days since `time_origin`; finite, nonnegative, strictly increasing |
| `depths` | `(nz,)` | m, positive downward; finite, nonnegative, strictly increasing |
| `theta` | `(nt,nz)` | Volumetric water content (m³ m⁻³); finite and in [0,1] |

The observations must form a complete rectangular grid with at least two times and two depths. NaN, Inf, duplicate coordinates and missing values are rejected. Unevenly spaced times and depths are permitted if the derivatives are computed by a neural network; finite differences require at least five equally spaced depths.

```python
import numpy as np

# times, depths and theta have the units and shapes given above
np.savez("observations.npz", times=times, depths=depths, theta=theta)
```

### CSV

A CSV file is a wide table with explicit time. The first column is `time`, and the names of the other columns are depths with the suffix `m`, for example:

```csv
time,0.05m,0.10m
0.0,0.20,0.21
0.5,0.22,0.23
```

`time` is the elapsed time in days, given as a number and not as a date. The depth columns must be in increasing order without duplicates or missing values. Time is never inferred from row numbers.

## Metadata

```yaml
schema_version: 1
name: heat_demo
kind: synthetic
observations: observations.npz
units:
  time: day
  depth: m
  water_content: fraction
depth_positive: down
time_origin: start_of_simulation
source: Manufactured heat-equation profile
license: MIT
```

| Field | Contents |
|---|---|
| `schema_version` | Always 1 (a training configuration has its own version number, 2) |
| `name` | Dataset name |
| `kind` | `synthetic` or `real`. It records the origin of the data and has no influence on the method, the soil type or the equation |
| `observations` | Path of the observations file relative to this folder, NPZ or CSV |
| `units` | Always `day`, `m`, `fraction` |
| `depth_positive` | Always `down` |
| `time_origin` | Reference time from which elapsed time is counted, with time zone. If it is unknown, state this explicitly |
| `source` | Simulation method or origin of the measurements, with citation or record number |
| `license` | License or permission; `not_specified` when undecided |
| `details` | Optional information on instruments, calibration, simulation settings, random seeds and preprocessing |

If a folder contains the same data as NPZ and CSV, the metadata specify which file is used. A template for real observations is in [metadata.example.yaml](../data/real/metadata.example.yaml).

**Measured data.** Convert dates to elapsed days and record the actual `time_origin` with its time zone. Document any aggregation of duplicate records, removal of missing values and imputation in `details`, together with instruments and calibration, and keep the original files separately. SoilWaDi neither interpolates nor imputes missing values.

**Synthetic data.** `details` may name a file with the reference solution for later evaluation. Reference equations or coefficients in the metadata are never used during structure selection or coefficient inversion.

## Rainfall scenarios of one column

To train an [operator](operator_guide.md), store several scenarios of the same column in one `scenarios.npz`:

| Array | Shape | Units and conventions |
|---|---|---|
| `scenario_ids` | `(ns,)` | Unique text labels |
| `split` | `(ns,)` | `train`, `validation` or `test` for each whole scenario |
| `times`, `depths` | `(nt,)`, `(nz,)` | As above, shared by all scenarios |
| `theta` | `(ns,nt,nz)` | Volumetric water content in [0,1] |
| `forcing_edges` | `(ni+1,)` | Boundaries of the forcing intervals in days; intervals of equal length, each boundary at an observation time |
| `precipitation`, `evaporation` | `(ns,ni)` | Rate in each interval, constant within the interval, in m d⁻¹; `evaporation` is either the potential or the actual rate |

The metadata of such a dataset also require a `column` section:

```yaml
observations: scenarios.npz
column:
  lower_boundary: free_drainage
  vegetation: none
  evaporation_depth: 0.03        # m; lower limit of the evaporation layer
  evaporation_kind: potential    # or actual
```

An example is in `data/synthetic/scenario_demo/`.

## Validation and training

```bash
soilwadi validate-data data/synthetic/heat_demo
```

Validation checks the metadata, file structure, coordinates and value ranges. It does not assess the quality of the observations.

A training configuration refers to the observations file itself, for example in `configs/`:

```yaml
data:
  path: ../data/synthetic/heat_demo/observations.npz
  format: npz
  units:
    time: day
    depth: m
    water_content: fraction
```

For CSV, specify the `.csv` file and set `format: csv`. Files that do not follow this format, for example with other units, can also be read; see the [user guide](two_stage_guide.md#3-prepare-the-data).
