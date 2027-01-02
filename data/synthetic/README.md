# Synthetic datasets

| Dataset | Contents | Used by |
|---|---|---|
| `heat_demo` | One manufactured profile that satisfies θ_t = 0.002 θ_zz, as NPZ and CSV with the same values | `configs/demo.yaml` |
| `scenario_demo` | 16 rainfall scenarios of one homogeneous bare-soil column, simulated by `examples/make_scenario_demo.py` | `configs/operator_demo.yaml`, see the [operator guide](../../docs/operator_guide.md) |

Both are small and only show how the tool is used. They cannot be used to judge its accuracy.

To add a dataset, create a folder in the [common format](../../docs/data_format.md) and record the generator, its settings and the seed in `details`. Known coefficients may be stored for later evaluation; they are never used during selection or inversion.
