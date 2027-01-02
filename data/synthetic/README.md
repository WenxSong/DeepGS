# Synthetic datasets

| Dataset | Contents | Used by |
|---|---|---|
| `heat_demo` | A manufactured solution of the linear diffusion equation θ_t = 0.002 θ_zz, as NPZ and CSV files with identical values | `configs/demo.yaml` |
| `scenario_demo` | 16 rainfall scenarios of one homogeneous bare-soil column, simulated by `examples/make_scenario_demo.py` | `configs/operator_demo.yaml`, see the [operator guide](../../docs/operator_guide.md) |

Both datasets are small and demonstrate the use of the software. They are not suitable for assessing its accuracy.

To add a dataset, create a folder in the [common format](../../docs/data_format.md) and record the simulation method, its settings and the random seed in `details`. Reference coefficients may be stored for later evaluation; they are never used during structure selection or coefficient inversion.
