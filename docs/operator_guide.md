# Prediction under new rainfall for one soil column

This workflow applies to a soil column that has been observed under many rainfall scenarios. It trains a neural operator, constrained by the identified governing equation, that predicts volumetric water content under new rainfall, including at depths without sensors. The approach is based on [Song et al. (2027)](https://doi.org/10.1016/j.advwatres.2026.105589).

![The operator advances the water-content profile over one forcing interval and is applied recursively](images/operator.png)

*Four-day prediction for rainfall that was not used in training, for a simulated column. The operator starts from the water content at three sensor depths (large dots) and is applied once per day with the rainfall and potential evaporation of that day. Lines: prediction. Small dots: numerical simulation.*

- **One governing equation.** The equation structure is selected once from all training scenarios together and then remains fixed.
- **Recursive prediction.** The operator learns the evolution of the water-content profile over one forcing interval, for example one day. For longer periods it is applied recursively: the state predicted at the end of one interval is the initial condition of the next.
- **Depths without sensors.** At these depths the residual of the governing equation, rather than observations, constrains the operator.

For a single observation period, use the [two-stage workflow](two_stage_guide.md) instead.

## Quick start

```bash
soilwadi validate-data data/synthetic/scenario_demo
soilwadi run configs/operator_demo.yaml --device cpu --output intermediate/runs/operator_demo
soilwadi predict intermediate/runs/operator_demo/operator/model.pt data/synthetic/scenario_demo/scenarios.npz --split test --depths 0.06 0.16 0.26 --output intermediate/runs/operator_demo/test_prediction.npz
```

The run takes about one minute on a CPU. It demonstrates the workflow only, because 12 training scenarios and 1000 training steps are far too few for an accurate operator.

## Data requirements

A dataset folder contains `scenarios.npz` and `metadata.yaml`. The arrays are described in the [data format](data_format.md#rainfall-scenarios-of-one-column).

- All scenarios must refer to the same bare-soil column with the same lower boundary condition.
- Each scenario is assigned as a whole to `train`, `validation` or `test`. `soilwadi run` never uses the test scenarios.
- Structure selection computes derivatives by finite differences and therefore requires equally spaced depths and low measurement noise. If only a few sensor depths are available, prescribe the equation structure instead (see `constraint` below).

The following command generates a larger example, here for a column whose saturated hydraulic conductivity decreases with depth:

```bash
python examples/make_scenario_demo.py intermediate/my_column --column smooth --scenarios 40 --days 5
```

## Configuration

`configs/operator_demo.yaml` is a suitable starting point. The following settings differ from the two-stage workflow:

| Setting | Meaning |
|---|---|
| `problem.soil` | `homogeneous`: the coefficient functions depend on water content. `heterogeneous`: they depend on water content and depth |
| `structure.selector` | `group` or `spline` for homogeneous soil, `spatial_group` for heterogeneous soil |
| `data.format` | Must be `scenarios` |
| `data.depths` | Sensor depths used to train the operator; all depths by default |
| `inversion.enabled` | Must be `false`, because the coefficient functions are learned jointly with the operator |
| `identification.scenarios`, `.depths` | Training scenarios and depths used for structure selection; by default all training scenarios and all depths below the evaporation layer |
| `identification.skip_after_forcing_change` | Period in days that is excluded after each change of the forcing, when the time derivative of water content is discontinuous |
| `operator.constraint` | `selected`: constrain the operator by the selected equation. `supplied`: use the structure given in `operator.terms`. `none`: train on the observations only |
| `operator.evaporation_depth` | Lower limit of the evaporation layer. The equation residual is not evaluated above this depth, because the governing equation has no sink term for evaporation; read from the metadata by default |
| `operator.training` | Network size, training steps, weight of the equation residual (`pde_weight`) and random seed |

**Weight of the equation residual.** Train operators with several values of `pde_weight`, for example 0.01, 0.1 and 1, and compare their `validation_rmse` in `summary.json`. In our evaluation we used the largest weight whose validation error remained within 10% of the lowest one. The validation error is computed at the sensor depths only.

**Training budget.** The default settings are a starting point. The evaluation below used `width: 128`, `rank: 128` and 20,000 training steps, which took about 10–15 minutes per operator on one GPU.

## Outputs

| File | Contents |
|---|---|
| `summary.json` | Selected terms, governing equation, validation error and scenarios in each subset |
| `selection/structure.json`, `coverage.json` | Result of structure selection; range of water content and scenarios that support it |
| `operator/model.pt` | Trained operator and its coefficient functions |
| `operator/history.json` | Training loss and validation error |

If no structure is selected, the operator is not trained and `summary.json` reports `skipped_no_structure`.

## Prediction

`soilwadi predict MODEL INPUT --output FILE.npz` accepts two types of input.

- **A scenario file.** The prediction starts from the first observed profile, and the error at each observed depth is reported. Evaluate the test scenarios (`--split test`) only once, after all settings have been fixed.
- **A forecast file**, which contains no later observations:

```python
import numpy as np

np.savez("forecast.npz",
         initial=[[0.22, 0.25, 0.27]],        # water content at the sensor depths, (n_scenarios, n_sensors)
         forcing_edges=[0.0, 1.0, 2.0],       # days; same interval length as in training
         precipitation=[[0.020, 0.0]],        # m/day, (n_scenarios, n_intervals)
         evaporation=[[0.002, 0.004]],        # potential evaporation, m/day
         times=[0.5, 1.0, 1.5, 2.0])          # requested output times
```

The output contains `theta` with shape `(n_scenarios, n_times, n_depths)`. A warning is issued when the rainfall, the evaporation or the initial state lies outside the range covered by the training data.

The same functions are available in Python:

```python
import soilwadi

result = soilwadi.run("configs/operator_demo.yaml", device="cpu", output="intermediate/runs/operator_python")
prediction = soilwadi.predict("intermediate/runs/operator_python/operator/model.pt", "forecast.npz", depths=[0.1, 0.2])
```

## Test results

We evaluated the workflow on two simulated bare-soil columns. One is homogeneous; in the other, the saturated hydraulic conductivity decreases smoothly from 0.40 m d⁻¹ at the surface to 0.10 m d⁻¹ at a depth of 0.5 m. The operators were trained on 70 scenarios with sensors at 0.05, 0.25 and 0.45 m. They then predicted 60 new scenarios of 7 days each, which were evaluated once according to criteria fixed in advance.

The table gives the root mean square error (RMSE) of volumetric water content (m³ m⁻³) at six depths **without** sensors, averaged over five random seeds:

| Column | Without equation | Homogeneous equation | Heterogeneous equation |
|---|---|---|---|
| Homogeneous | 0.0093 | **0.0075** | 0.0079 |
| Saturated hydraulic conductivity decreasing with depth | 0.0099 | 0.0142 | **0.0079** |

- **A consistent equation improves the prediction.** The equation that matches the soil type reduced the RMSE by about 20% for both columns (95% bootstrap confidence intervals over the scenarios: 13–26% and 16–24%).
- **An inconsistent equation degrades it.** For the heterogeneous column, the RMSE with the homogeneous equation was 43% higher than without any equation.
- **The heterogeneous equation is the safer choice when the soil type is uncertain.** For the homogeneous column it increased the RMSE by only about 5% relative to the homogeneous equation (95% bootstrap confidence interval 0–10%).

The choice of equation had much less influence at the sensor depths. A low error at the sensors therefore does not confirm the assumed soil type.

The evaluation used simulations without noise, rainfall drawn from the same distribution as in training, and prescribed equation structures. Structure selection was performed separately on the 70 training scenarios and identified the same terms for both columns.

## Limitations

- A trained operator applies to one soil column. Another soil, lower boundary condition or interval length requires new training.
- Errors accumulate during recursive prediction. Predictions for rainfall or water content outside the training range are extrapolations.
- The coefficient functions learned with the operator regularize the prediction. In our evaluation they deviated clearly from the reference functions, so they must not be interpreted as hydraulic conductivity or soil water diffusivity. Use the [two-stage inversion](two_stage_guide.md) to estimate coefficient functions.
- Layered columns with abrupt interfaces, vegetated columns and field observations have not been evaluated.
