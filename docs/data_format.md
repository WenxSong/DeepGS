# Standard data format

Every dataset, simulated or observed, is a folder with two files: the observations and a short description.

```text
<dataset>/
├── metadata.yaml
└── observations.npz          # or observations.csv
```

![Each row of the table is one time and each column is one depth](images/data_layout.png)

*Depth is positive downward. Each sensor depth is one column of `theta`, and each observation time is one row.*

## Observations file

### NPZ

| Array | Shape | Units and conventions |
|---|---|---|
| `times` | `(nt,)` | Elapsed days since `time_origin`; finite, nonnegative, strictly increasing |
| `depths` | `(nz,)` | m, positive downward; finite, nonnegative, strictly increasing |
| `theta` | `(nt,nz)` | Volumetric water content; finite and in [0,1] |

The grid must be complete and rectangular, with at least two times and two depths. NaN, Inf, duplicate coordinates and missing cells are rejected. Times and depths may be unevenly spaced if a network computes the derivatives; finite differences need at least five equally spaced depths.

```python
import numpy as np

# times, depths and theta are already in the units and shapes above
np.savez("observations.npz", times=times, depths=depths, theta=theta)
```

### CSV

CSV uses a wide table with explicit time: the first column is `time`, and the remaining column names are depths ending in `m`. This example only illustrates the format:

```csv
time,0.05m,0.10m
0.0,0.20,0.21
0.5,0.22,0.23
```

`time` is a numeric count of elapsed days, not a date string. Depth columns must increase numerically, with no duplicates or gaps. Time is never inferred from row numbers.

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
| `kind` | `synthetic` or `real`. It only says where the data came from and does not influence the method, the soil type or the equation |
| `observations` | Path of the observations file relative to this folder, NPZ or CSV |
| `units` | Always `day`, `m`, `fraction` |
| `depth_positive` | Always `down` |
| `time_origin` | Start of elapsed time; state explicitly when the actual start and timezone are unknown, and do not invent a date |
| `source` | Generation method or observation source, with citation or record |
| `license` | License or permission; `not_specified` when undecided |
| `details` | Optional mapping for instruments, generation settings, seeds and preprocessing records |

If a folder holds the same data as NPZ and CSV, the metadata names the one to use. A template for real observations is in [metadata.example.yaml](../data/real/metadata.example.yaml).

**Real data.** Convert absolute datetimes to elapsed days first, keeping the actual `time_origin` and timezone. Record any aggregation of duplicate records, removal of missing values and manual imputation explicitly; the tool does not fill with zeros or interpolate on its own. Instruments, calibration and processing steps can go in `details`, with the original inputs kept separately.

**Synthetic data.** `details` may name a file with the known solution for later evaluation. Known equations or coefficients in the metadata are never used during selection or inversion.

## Rainfall scenarios of one column

To train an [operator](operator_guide.md), store several scenarios of the same column in one `scenarios.npz`:

| Array | Shape | Units and conventions |
|---|---|---|
| `scenario_ids` | `(ns,)` | Unique text labels |
| `split` | `(ns,)` | `train`, `validation` or `test` for each whole scenario |
| `times`, `depths` | `(nt,)`, `(nz,)` | As above, shared by all scenarios |
| `theta` | `(ns,nt,nz)` | Volumetric water content in [0,1] |
| `forcing_edges` | `(ni+1,)` | Start and end of each forcing interval in days; equal lengths, each edge at an observation time |
| `precipitation`, `evaporation` | `(ns,ni)` | Constant rate in each interval, m/day; `evaporation` may be the potential or the actual rate |

The metadata of such a dataset also needs a `column` section:

```yaml
observations: scenarios.npz
column:
  lower_boundary: free_drainage
  vegetation: none
  evaporation_depth: 0.03        # m; evaporation is taken from the soil above this depth
  evaporation_kind: potential    # or actual
```

An example is in `data/synthetic/scenario_demo/`.

## Validation and training

```bash
soilwadi validate-data data/synthetic/heat_demo
```

Validation checks the metadata, file structure, coordinates and value ranges. It does not judge the quality of the observations.

Training still points to a specific file, for example from a configuration in `configs/`:

```yaml
data:
  path: ../data/synthetic/heat_demo/observations.npz
  format: npz
  units:
    time: day
    depth: m
    water_content: fraction
```

For CSV, point to the `.csv` file and set `format: csv`. Files that do not follow this format, for example in other units, can also be read; see the [user guide](two_stage_guide.md#3-prepare-the-data).
