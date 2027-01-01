# Synthetic observations

`heat_demo/` contains an independent manufactured profile satisfying
`theta_t = 0.002 theta_zz`. Its NPZ and explicit-time CSV files are equivalent;
`metadata.yaml` records the source, time origin and MIT license.

```bash
soilwadi validate-data data/synthetic/heat_demo
```

This is a small tool demonstration, not a Richards-equation recovery benchmark.
Short training on it checks execution and does not establish recovery accuracy.

`scenario_demo/` contains 16 rainfall scenarios of one homogeneous bare-soil column,
simulated by `examples/make_scenario_demo.py`. It demonstrates the
[operator workflow](../../docs/operator_guide.md) and is also too small to judge accuracy.

Additional synthetic datasets should each have a separate directory with
`metadata.yaml` and one canonical observations file. Record the generator,
settings and seed in `details` where applicable. Analytic coefficients or
reference terms may be supplied for explicit evaluation; they must not be used
to infer selected terms or constraints automatically during training.

The common format is described in [data format](../../docs/data_format.md).
