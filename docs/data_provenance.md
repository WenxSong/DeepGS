# Research data and licensing

## What is public

| Data | Where | Source |
|---|---|---|
| `heat_demo` | `data/synthetic/heat_demo/` | Manufactured profile from `examples/make_demo.py` |
| `scenario_demo` | `data/synthetic/scenario_demo/` | Rainfall scenarios simulated by `examples/make_scenario_demo.py` with its own Richards solver |
| Template for observations | `data/real/metadata.example.yaml` | Placeholders only |

Both demonstrations are independent of the research data and carry the MIT license of the code. They show how the tool is used and do not test whether it recovers the Richards equation.

## What is not distributed

The data below stay on the author's computer until their license is confirmed. Git ignores them, and the packages contain only their description. Hashes and locations are in [data_manifest.json](data_manifest.json).

| Data | Local path | Description |
|---|---|---|
| Homogeneous loam | `intermediate/data/th.txt` | Simulation used with DNN-GSR |
| Heterogeneous loam | `intermediate/data/loam_all_0.2/` | Simulation `th.txt` with parameter profiles `ks.npy`, `alpha.npy`, `n.npy` |
| Six soil-column records | `data/real/<case>/` | Observations; see [real observations](../data/real/README.md) |

The [public Extended-DeepGS record](https://zenodo.org/records/14551650) has a CC BY 4.0 license, but none of its five `th.txt` files is identical to the two local ones, and it contains no parameter profiles. Its license therefore does not cover the local data.

## Known issues in the heterogeneous case

- **Saturated conductivity.** `ks.npy` has 100 values for 101 depths. The author confirmed that they belong to the nodes, so the last node is probably missing. The loader repeats the last value. This does not affect comparisons at 0.05–0.25 m.
- **Water-content limits.** θ_s = 0.43 and θ_r = 0.078 are constant with depth, as confirmed by the author. The spatial variation in Table 1 of the paper belongs to other cases.
- **Closure.** Over the full profile, the data and parameters do not satisfy the equation exactly; the error is about 0.09–0.10. This is too large for rounding and has not been explained, so the parameters should not be treated as fully verified.
