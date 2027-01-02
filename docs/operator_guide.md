# Predicting new rainfall for one soil column

Use this workflow when one soil column was observed under many rainfall scenarios and you want to predict water content under new rainfall, including at depths without sensors.

![The operator advances the water-content profile by one rainfall interval and is applied repeatedly](images/operator.png)

*A four-day prediction for rainfall not used in training, on a simulated column. The operator starts from three sensor readings (large dots) and is applied once per day with that day's rainfall and evaporation. Lines: prediction. Small dots: simulation.*

- **One equation.** The terms are selected once from all training scenarios together, then stay fixed.
- **One step, repeated.** The operator learns how the water-content profile changes over one interval, for example one day. Longer predictions repeat that step.
- **Depths without sensors.** There, the selected equation takes the place of observations.

If you have only one observed period, use the [two-stage workflow](two_stage_guide.md) instead.

## Quick start

```bash
soilwadi validate-data data/synthetic/scenario_demo
soilwadi run configs/operator_demo.yaml --device cpu --output intermediate/runs/operator_demo
soilwadi predict intermediate/runs/operator_demo/operator/model.pt data/synthetic/scenario_demo/scenarios.npz --split test --depths 0.06 0.16 0.26 --output intermediate/runs/operator_demo/test_prediction.npz
```

The run takes about a minute on a CPU. It checks that the workflow runs; 12 training scenarios and 1000 steps are far too few for an accurate operator.

## Prepare your data

A dataset folder holds `scenarios.npz` and `metadata.yaml`. The arrays are described in the [data format](data_format.md#rainfall-scenarios-of-one-column).

- All scenarios must come from the same column, with the same lower boundary and no vegetation.
- Assign whole scenarios to `train`, `validation` or `test`. The test scenarios are never used by `soilwadi run`.
- Structure selection uses finite differences, so it needs equally spaced depths and little noise. If you only have a few sensor depths, supply the equation yourself (see `constraint` below).

To generate a larger example, or a column whose conductivity decreases with depth:

```bash
python examples/make_scenario_demo.py intermediate/my_column --column smooth --scenarios 40 --days 5
```

## Configuration

Start from `configs/operator_demo.yaml`. Settings that differ from the two-stage workflow:

| Setting | Meaning |
|---|---|
| `problem.soil` | `homogeneous`: coefficients depend on water content. `heterogeneous`: they also depend on depth |
| `structure.selector` | `group` or `spline` for homogeneous soil, `spatial_group` for heterogeneous soil |
| `data.format` | Must be `scenarios` |
| `data.depths` | Sensor depths used to train the operator; all depths by default |
| `inversion.enabled` | Must be `false`; the operator learns its coefficients itself |
| `identification.scenarios`, `.depths` | Training scenarios and depths used to select the structure; by default all scenarios and every depth below the evaporating layer |
| `identification.skip_after_forcing_change` | Days to skip after each change of rainfall, where the time derivative jumps |
| `operator.constraint` | `selected`: use the selected equation. `supplied`: use `operator.terms`. `none`: learn from data only |
| `operator.evaporation_depth` | The equation is not applied above this depth, because evaporation removes water there; read from the metadata by default |
| `operator.training` | Network size, steps, equation weight (`pde_weight`) and seed |

**Choosing the equation weight.** Train with several values, for example 0.01, 0.1 and 1, and compare `validation_rmse` in `summary.json`. Our tests used the largest weight whose validation error stayed within 10% of the best one. The validation error covers sensor depths only.

**Budget.** The defaults are a starting point. The tests below used `width: 128`, `rank: 128` and 20,000 steps, about 10–15 minutes per operator on one GPU.

## Outputs

| File | Contents |
|---|---|
| `summary.json` | Selected terms, equation, validation error, scenarios in each split |
| `selection/structure.json`, `coverage.json` | Selection result; water contents and scenarios that support it |
| `operator/model.pt` | Operator and its learned coefficients |
| `operator/history.json` | Training and validation errors |

If no structure is selected, the operator is skipped and `summary.json` reports `skipped_no_structure`.

## Predict

`soilwadi predict MODEL INPUT --output FILE.npz` accepts two kinds of input.

- **A scenario file.** Prediction starts from the first observed profile, and the error at each observed depth is printed. Use `--split test` once, after all choices are made.
- **A forecast file** without later observations:

```python
import numpy as np

np.savez("forecast.npz",
         initial=[[0.22, 0.25, 0.27]],        # water content at the sensor depths, (n_scenarios, n_sensors)
         forcing_edges=[0.0, 1.0, 2.0],       # days; same interval length as in training
         precipitation=[[0.020, 0.0]],        # m/day, (n_scenarios, n_intervals)
         evaporation=[[0.002, 0.004]],        # potential evaporation, m/day
         times=[0.5, 1.0, 1.5, 2.0])          # requested output times
```

The output holds `theta` with shape `(n_scenarios, n_times, n_depths)`. The command warns when rainfall, evaporation or the starting state lies outside the training range.

The same functions are available in Python:

```python
import soilwadi

result = soilwadi.run("configs/operator_demo.yaml", device="cpu", output="intermediate/runs/operator_python")
prediction = soilwadi.predict("intermediate/runs/operator_python/operator/model.pt", "forecast.npz", depths=[0.1, 0.2])
```

## Test results

We tested the workflow on two simulated bare-soil columns: a homogeneous one, and one whose saturated conductivity falls smoothly from 0.40 m/day at the top to 0.10 m/day at 0.5 m. Operators were trained on 70 scenarios with sensors at 0.05, 0.25 and 0.45 m. They then predicted 7 days for 60 new scenarios that were scored once, under rules fixed beforehand.

Mean error (RMSE of volumetric water content) at six depths **without** sensors, averaged over five training seeds:

| Column | No equation | Homogeneous equation | Heterogeneous equation |
|---|---|---|---|
| Homogeneous | 0.0093 | **0.0075** | 0.0079 |
| Conductivity decreasing with depth | 0.0099 | 0.0142 | **0.0079** |

- **The matching equation helps.** It lowered the error by about 20% on both columns (95% intervals 13–26% and 16–24%).
- **A wrong soil assumption hurts.** On the heterogeneous column, the homogeneous equation was 43% worse than using no equation.
- **If you are unsure, choose `heterogeneous`.** On the homogeneous column it cost only about 5% (95% interval 0–10%).

At the sensor depths the choice of equation mattered much less, so a good fit there does not show that the soil assumption is right.

These runs used noise-free simulations, rainfall drawn from the same distribution as in training, and equations supplied by us. Structure selection on the 70 training scenarios, run separately, found the same terms for both columns.

## Limits

- One trained operator serves one column. A different soil, lower boundary or interval length needs new training.
- Errors accumulate over repeated steps, and predictions beyond the training range of rainfall or water content are extrapolation.
- The learned coefficients only help the prediction. In our tests they differed clearly from the true soil properties, so do not report them as hydraulic conductivity or diffusivity. Use the [two-stage inversion](two_stage_guide.md) for coefficients.
- Layered columns with abrupt interfaces, vegetation and field observations have not been tested.
