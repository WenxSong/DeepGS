# How the methods work

SoilWaDi builds on four published methods that find the equation of soil water flow from observed water content. All four extend sparse regression of differential equations (SINDy) to soil, where the coefficients change with water content. This document explains the shared idea, then each method, then the package that combines them. To run the tool, see the [user guide](two_stage_guide.md).

## 1. The problem

With depth $z$ positive downward, the Richards equation for homogeneous soil can be written in terms of water content θ alone:

$$\theta_t = \partial_z\big(D(\theta)\,\theta_z\big) - \partial_z K(\theta)$$

Expanded, it contains exactly three terms, whose coefficients are soil hydraulic properties:

$$\theta_t = f_1(\theta)\,\theta_z + f_2(\theta)\,\theta_{zz} + f_3(\theta)\,\theta_z^2,\qquad f_1=-\frac{dK}{d\theta},\quad f_2=D,\quad f_3=\frac{dD}{d\theta}$$

This is the core difficulty: **the coefficients are not constants but functions of θ.** A method must find out which terms belong in the equation and, at the same time, how their coefficients change with water content.

In heterogeneous soil the coefficients also depend on depth, and a term without any derivative of θ appears:

$$\theta_t = f_0(\theta,z) + f_1(\theta,z)\,\theta_z + f_2(\theta,z)\,\theta_{zz} + f_3(\theta,z)\,\theta_z^2$$

Here $f_2=K\,\partial_\theta\psi$ and $f_3=K\,\partial^2_\theta\psi+\partial_\theta K\,\partial_\theta\psi$ contain only local properties, while $f_0$ and $f_1$ also contain the change of the soil parameters with depth (Song et al., 2025, Eqs. 4–8). This form holds for soil that changes smoothly; abrupt layer interfaces need additional treatment.

## 2. Five shared steps

```mermaid
flowchart LR
    A[Water-content observations] --> B[Field reconstruction and differentiation]
    B --> C[Candidate library]
    C --> D[Coefficient representation]
    D --> E[Structure selection]
    E --> F[Coefficient inversion]
```

The methods follow the same steps and differ mainly in how they represent the coefficients:

![How each method represents a coefficient that depends on water content](images/coefficient_forms.png)

*Each panel describes the same known diffusivity D(θ) of a loam (grey) in the form used by one method. For Extended-DeepGS, the saturated conductivity decreases with depth. The panels show the representations, not results from observations.*

| Method | Paper | Problem addressed |
|---|---|---|
| DNN-GSR | [Song et al., 2022](https://doi.org/10.1029/2022WR031926) | Coefficients change with θ |
| DeepGS | [Song et al., 2023](https://doi.org/10.1029/2022WR034122) | Sparse, noisy observations give unreliable derivatives |
| Extended-DeepGS | [Song et al., 2025](https://doi.org/10.1029/2024WR037786) | In heterogeneous soil, coefficients also change with depth |
| Spline-SR | [Song et al., 2026](https://doi.org/10.1029/2026WR045026) | Grouped coefficients are discrete and sensitive to noise |

| Step | DNN-GSR | DeepGS | Extended-DeepGS | Spline-SR |
|---|---|---|---|---|
| Field reconstruction | Finite differences or a network | Network | Network | Network |
| Equation constrains the field | No | **Yes**, alternating with selection | Yes, after selection | During inversion only |
| Candidate library | 1 + 9 terms, up to order 3 | Same | Same | **1 + 14 terms, up to order 4** |
| Coefficient during selection | One value per θ group | One value per θ group | One value per (z, θ) group | **Cubic B-spline of θ** |
| Structure selection | Threshold on the group norm | Same | Same | **Removes the weakest term one by one** |
| Choice of model | AIC-type score or Pareto front | AIC-type score | AIC-type score | **Knee of the error–complexity curve** |
| Final coefficient | Points and a fitted polynomial | Network $f_i(\theta)$ | Network $f_i(\theta,z)$ | **Nonnegative cubic polynomial** |

## 3. The methods

### 3.1 DNN-GSR: group sparse regression

Samples with similar water content have approximately the same coefficients. Samples are therefore grouped by θ rather than by time or space, which is the starting point of all four methods.

1. Differentiate the observations, with finite differences for noiseless data and a neural network for noisy data.
2. Normalize the columns, sort by θ and split into narrow windows (width about 0.001).
3. Fit a local regression in each group $g$: $\theta_t^{(g)} = \Theta^{(g)}\xi^{(g)}$.
4. Delete a whole term when the norm of its coefficients over all groups falls below a threshold, then refit (SGTR).
5. Try many thresholds and choose the model with the best score:

$$L = N\ln\!\big(\mathrm{RSS}/N+\epsilon\big)+2k$$

6. Remove outliers among the grouped coefficients and fit a polynomial.

**Limits.** The groups are independent, so each coefficient is a set of separate points. The result depends on the quality of the derivatives, and the soil must be homogeneous.

### 3.2 DeepGS: regression and PINN in a loop

Sparse regression supplies the structure of the equation. The equation then acts as a physical constraint that corrects the field and its derivatives, which in turn improves the regression.

$$\mathcal L = \omega_d\mathcal L_d + \omega_p\mathcal L_p + \gamma\|\xi\|_0,\quad \mathcal L_p=\Big\|\theta_t-\sum_i N_i\,\xi_i(\theta)\Big\|^2$$

The $\ell_0$ term cannot be optimized directly, so group sparse regression takes its place and training alternates (Algorithm 2 of the paper):

1. **Pretraining** ($10^4$–$10^5$ steps): fit the field network to the data only.
2. Predict the candidate library and run group sparse regression for a first structure.
3. **Alternating training** (about $5\times10^5$ steps): train the field and coefficient networks together, and repeat the regression every $10^5$ steps to update the structure.
4. **Final training** (about $10^5$ steps): keep the structure fixed and continue.

The paper used $\omega_d=100$ and $10^4$ residual points; Halton sequences were clearly better than random points.

### 3.3 Extended-DeepGS: coefficients that change with depth

- **Selection** (Algorithm 1): group by depth first, then by θ within each depth. The unknowns become $\xi(\bar\theta^{(i,k)},z_i)$.
- **Coefficients** (Algorithm 2): θ and z each pass through a small network, and the two are joined to give $\xi_i(\theta,z)$. The paper used $\omega_p=10$, $\omega_d=1$ and $2\times10^5$ residual points.
- The structure is selected once and **not** updated during training.

**Limit.** Joining the two branches linearly represents $a(\theta)+b(z)$, so an interaction between θ and z cannot be expressed. SoilWaDi offers a nonlinear join (`architecture: fusion`) that can represent it; its accuracy still needs paired experiments.

### 3.4 Spline-SR: continuous curves, two independent stages

Discrete values are replaced by continuous functions, and the work is split into two stages: select the structure, then determine the coefficients. The method was developed for real soil-column observations.

**Selection.** Each coefficient is a B-spline curve, and the regression stays linear in the spline coefficients:

$$\xi_j(\theta)=\sum_{k=1}^{K}\beta_{jk}B_k(\theta),\qquad \Phi_{q,j,k}=\tilde a_{qj}\,B_k(\bar\theta_l),\ \ q\in G_l$$

1. Reconstruct the field with a network and compute the library of 1 + 14 terms.
2. Normalize the columns and group by θ. The splines are evaluated at the group centres $\bar\theta_l$, so neighbouring groups share one curve. With $K=10$, 15 terms have 150 unknowns.
3. Solve one ridge regression over all groups: $\min\|\tilde y-\Phi_S\beta_S\|^2+\lambda\|\beta_S\|^2$.
4. Remove the term with the smallest spline norm $\|\beta_j\|_2$, refit, and repeat until no term is left. This gives 16 models, including the empty one.
5. Choose the model at the knee of the error–complexity curve.

**Inversion.** With the structure fixed, a new field network is trained, and each coefficient is a cubic polynomial with nonnegative parameters:

$$f_j(\theta)=s_j\sum_{k=0}^{3}c_{jk}\,q^k,\quad c_{jk}\ge 0,\quad q=\frac{\theta-\theta_{\min}}{\theta_{\max}-\theta_{\min}}\in[0,1]$$

This fixes the sign of each coefficient, whether it rises or falls, and the direction of its curvature. The signs $s=(-1,+1,+1)$ come from physical knowledge. At every step, the parameters $c_{jk}$ are solved by bounded least squares and the field network is then updated with Adam. The loss is $100\mathcal L_d+\mathcal L_{\rm PDE}$ with 2000 collocation points, 90% of them placed where the observed water content changes fastest.

## 4. What SoilWaDi uses

SoilWaDi follows the two-stage idea of Spline-SR for all methods: **select the structure once, then determine the coefficients with the structure fixed.** The building blocks of the four papers become interchangeable choices:

| Choice in SoilWaDi | Comes from |
|---|---|
| Selector `group` | DNN-GSR, DeepGS |
| Selector `spatial_group` | Extended-DeepGS |
| Selector `spline` | Spline-SR |
| Coefficients `network` | DeepGS, Extended-DeepGS |
| Coefficients `polynomial` | Spline-SR |
| Coefficients `bspline`, `architecture: fusion`, operator for new rainfall | New in SoilWaDi |

A new combination of these parts has not been validated just because each part was published; see [what has been verified](release_validation.md). To run the methods with their original sequence of steps, such as the alternating training of DeepGS, see the [project history](history.md#running-the-published-pipelines).

**Operator for new rainfall.** The operator takes the rainfall and evaporation of one interval, the water content at the sensor depths at its start, and a depth and time, and returns the water content. Training minimizes the misfit at the sensors plus the residual of the selected equation below the evaporating layer. The coefficients are learned together with the operator. Usage and test results are in the [operator guide](operator_guide.md).

## 5. Package structure

```text
src/soilwadi/
│   Entry points
├── api.py                # discover, run, select, invert, load_model, load_operator, predict
├── discovery.py          # discover: both stages from arrays, without files
├── cli.py                # Command line
├── workflow.py           # Two-stage run from a configuration
│
│   Configuration and data
├── experiment.py         # Configuration sections and validation
├── capabilities.py       # Supported combinations
├── template_api.py       # Writes editable configurations from templates/
├── data.py, datasets.py  # Reading, resampling, noise; dataset format
│
│   Stage 1: structure selection
├── library.py            # Candidate terms and their derivatives
├── grouping.py           # Groups by θ or (z, θ), normalization
├── sparse.py             # SGTR, spline elimination, scores, knee
├── selection.py          # The selection stage
│
│   Stage 2: coefficient inversion
├── networks.py           # Field and coefficient networks
├── pinn.py               # Data fitting and physics-informed training
├── coefficients.py       # Coefficient representations
├── bspline.py            # Differentiable B-splines
├── inversion.py          # Nonnegative polynomial, collocation points
├── fixed_inversion.py    # The inversion stage
│
│   New rainfall
├── scenarios.py          # Several rainfall scenarios of one column
├── operators.py          # Operator network and repeated prediction
├── operator_training.py  # Training constrained by the selected equation
├── scenario_workflow.py  # Scenario run and the predict command
│
│   Shared
├── contracts.py          # Results passed between stages
├── artifacts.py          # Saving results and reloading models
├── provenance.py         # File hashes and run records
├── physics.py            # van Genuchten K, D and their derivatives
├── utils.py              # Device, seeds, JSON
└── config.py, pipelines.py  # The published pipelines
```
