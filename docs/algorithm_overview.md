# Methods

SoilWaDi builds on four published methods that identify the governing equation of soil water flow from observations of volumetric water content. All four extend the sparse identification of nonlinear dynamics (SINDy) to partial differential equations whose coefficients are functions of water content. This document introduces the common theory, then each method, and finally their implementation in the package. Instructions for running the software are in the [user guide](two_stage_guide.md).

## 1. Governing equation

For one-dimensional vertical flow in a homogeneous soil, with depth $z$ positive downward, the water-content form of the Richards equation is

$$\theta_t = \partial_z\big(D(\theta)\,\theta_z\big) - \partial_z K(\theta)$$

where $K(\theta)$ is the unsaturated hydraulic conductivity and $D(\theta)$ the soil water diffusivity. Its expanded form contains three derivative terms, whose coefficient functions are determined by the soil hydraulic properties:

$$\theta_t = f_1(\theta)\,\theta_z + f_2(\theta)\,\theta_{zz} + f_3(\theta)\,\theta_z^2,\qquad f_1=-\frac{dK}{d\theta},\quad f_2=D,\quad f_3=\frac{dD}{d\theta}$$

The central difficulty is that **the coefficients are functions of θ, not constants.** A method must therefore identify the equation structure and the constitutive dependence of its coefficients on water content at the same time.

In heterogeneous soils the coefficient functions also depend on depth, and a source term that contains no derivative of θ appears:

$$\theta_t = f_0(\theta,z) + f_1(\theta,z)\,\theta_z + f_2(\theta,z)\,\theta_{zz} + f_3(\theta,z)\,\theta_z^2$$

Here $\psi$ is the soil water pressure head. The functions $f_2=K\,\partial_\theta\psi$ and $f_3=K\,\partial^2_\theta\psi+\partial_\theta K\,\partial_\theta\psi$ depend only on the local soil hydraulic properties, whereas $f_0$ and $f_1$ also contain the vertical gradients of the soil hydraulic parameters (Song et al., 2025, Eqs. 4–8). This form requires hydraulic properties that vary smoothly with depth; abrupt layer interfaces need additional treatment.

### Terminology

| Term | Meaning in this documentation |
|---|---|
| Volumetric water content, θ | Volume of water per bulk volume of soil (m³ m⁻³) |
| Candidate library | Matrix of candidate terms, such as θ_z and θ_zz, evaluated at the sampled depths and times |
| Equation structure | The set of terms that remain in the governing equation |
| Coefficient function | The coefficient of one term as a function of θ, and also of z in heterogeneous soils |
| Structure selection | Identification of the equation structure by sparse regression |
| Coefficient inversion | Estimation of the coefficient functions for a fixed equation structure |
| Equation residual | Difference between the two sides of the governing equation at a given depth and time |
| Collocation points | Depths and times at which the equation residual is evaluated during training |

## 2. Common workflow

```mermaid
flowchart LR
    A[Observations of water content] --> B[Field reconstruction and differentiation]
    B --> C[Candidate library]
    C --> D[Coefficient representation]
    D --> E[Structure selection]
    E --> F[Coefficient inversion]
```

The four methods share this workflow and differ mainly in their representation of the coefficient functions:

![Representation of a coefficient function in each method](images/coefficient_forms.png)

*Each panel represents the same reference soil water diffusivity D(θ) of a loam (grey) in the form used by one method. For Extended-DeepGS, the saturated hydraulic conductivity decreases with depth. The panels illustrate the representations and are not inversion results.*

| Method | Paper | Problem addressed |
|---|---|---|
| DNN-GSR | [Song et al., 2022](https://doi.org/10.1029/2022WR031926) | Coefficients that depend on θ |
| DeepGS | [Song et al., 2023](https://doi.org/10.1029/2022WR034122) | Inaccurate derivatives from sparse and noisy observations |
| Extended-DeepGS | [Song et al., 2025](https://doi.org/10.1029/2024WR037786) | Coefficients that depend on both θ and depth in heterogeneous soils |
| Spline-SR | [Song et al., 2026](https://doi.org/10.1029/2026WR045026) | Discrete, noise-sensitive coefficients from grouped regression |

| Step | DNN-GSR | DeepGS | Extended-DeepGS | Spline-SR |
|---|---|---|---|---|
| Derivatives | Finite differences or neural network | Neural network | Neural network | Neural network |
| Physical constraint on the field | None | **Yes**, alternating with structure selection | Yes, after structure selection | During coefficient inversion only |
| Candidate library | 1 + 9 terms, derivatives up to third order | Same | Same | **1 + 14 terms, derivatives up to fourth order** |
| Coefficients during selection | Piecewise constant in θ | Piecewise constant in θ | Piecewise constant in (z, θ) | **Cubic B-splines of θ** |
| Sparse regression | Sequential thresholding of group norms (SGTR) | Same | Same | **Ridge regression with backward elimination** |
| Model selection | AIC-type criterion or Pareto front | AIC-type criterion | AIC-type criterion | **Knee point of the error–complexity curve** |
| Final coefficient function | Discrete values with a fitted polynomial | Neural network $f_i(\theta)$ | Neural network $f_i(\theta,z)$ | **Cubic polynomial with sign constraints** |

## 3. The methods

### 3.1 DNN-GSR: group sparse regression

The coefficients are approximately constant among samples with similar water content. The samples are therefore grouped by θ rather than by time or depth, and the same terms are required in all groups (group sparsity). The later methods build on this idea.

1. Compute the derivatives of θ by finite differences for noise-free data, or by automatic differentiation of a neural network for noisy data.
2. Normalize the library columns, sort the samples by θ and divide them into narrow windows (width about 0.001).
3. Solve a local linear regression in each group $g$: $\theta_t^{(g)} = \Theta^{(g)}\xi^{(g)}$.
4. Remove a term from all groups when the norm of its coefficients over the groups falls below a threshold, and repeat the regression with the remaining terms. This is sequential grouped threshold ridge regression (SGTR).
5. Repeat the regression over a range of thresholds and select the model that minimizes the AIC-type criterion

$$L = N\ln\!\big(\mathrm{RSS}/N+\epsilon\big)+2k$$

where $N$ is the number of samples, RSS the residual sum of squares, $k$ the number of terms and $\epsilon$ a constant that sets how much a term must reduce the normalized RSS to be retained.

6. Remove outliers from the grouped coefficients and fit a polynomial to them.

**Limitations.** The groups are solved separately, so each coefficient function is obtained only as discrete values. The result depends on the accuracy of the derivatives, and the soil must be homogeneous.

### 3.2 DeepGS: alternating sparse regression and physics-informed training

Group sparse regression provides the equation structure. The identified equation then acts as a physical constraint on the neural network, which improves the reconstructed field and its derivatives and, in turn, the next regression. The loss function is

$$\mathcal L = \omega_d\mathcal L_d + \omega_p\mathcal L_p + \gamma\|\xi\|_0,\quad \mathcal L_p=\Big\|\theta_t-\sum_i N_i\,\xi_i(\theta)\Big\|^2$$

where $\mathcal L_d$ is the data loss, $\mathcal L_p$ the loss of the equation residual and $N_i$ the candidate terms. The $\ell_0$ penalty is not differentiable, so group sparse regression replaces it and the training alternates between the two (Algorithm 2 of the paper):

1. **Pretraining** ($10^4$–$10^5$ steps): train the field network on the data loss only.
2. **Initial structure**: evaluate the candidate library with the network and apply group sparse regression.
3. **Alternating training** (about $5\times10^5$ steps): train the field and coefficient networks jointly, and update the structure by group sparse regression every $10^5$ steps.
4. **Final training** (about $10^5$ steps): continue with the structure fixed.

The paper used $\omega_d=100$ and $10^4$ collocation points. Halton sequences gave clearly better results than uniformly random sampling.

### 3.3 Extended-DeepGS: heterogeneous soils

- **Structure selection** (Algorithm 1): the samples are grouped by depth and then by θ within each depth. The unknowns become $\xi(\bar\theta^{(i,k)},z_i)$.
- **Coefficient functions** (Algorithm 2): θ and $z$ enter two separate branch networks whose outputs are combined into $\xi_i(\theta,z)$. The paper used $\omega_p=10$, $\omega_d=1$ and $2\times10^5$ collocation points.
- The structure is selected once and is **not** updated during training.

**Limitation.** A linear combination of the two branches represents only additive functions $a(\theta)+b(z)$ and cannot describe an interaction between θ and $z$. SoilWaDi provides a nonlinear combination (`architecture: fusion`) that can represent such an interaction. Its accuracy has not yet been evaluated against the additive form.

### 3.4 Spline-SR: spline coefficient functions and separate inversion

Continuous spline functions replace the discrete grouped coefficients, and the identification is divided into two stages, structure selection and coefficient inversion. The method was developed for observations from real soil columns.

**Structure selection.** Each coefficient function is a cubic B-spline, so the regression remains linear in the spline coefficients $\beta_{jk}$:

$$\xi_j(\theta)=\sum_{k=1}^{K}\beta_{jk}B_k(\theta),\qquad \Phi_{q,j,k}=\tilde a_{qj}\,B_k(\bar\theta_l),\ \ q\in G_l$$

1. Reconstruct the field with a neural network and evaluate the library of 1 + 14 terms.
2. Normalize the library columns and group the samples by θ. The basis functions are evaluated at the group centres $\bar\theta_l$, so all groups share one continuous function for each term. With $K=10$ basis functions, 15 terms have 150 unknowns.
3. Solve one ridge regression over all groups: $\min\|\tilde y-\Phi_S\beta_S\|^2+\lambda\|\beta_S\|^2$.
4. Apply backward elimination: remove the term with the smallest norm of spline coefficients $\|\beta_j\|_2$, repeat the regression, and continue until no term remains. This yields 16 nested models, including the empty one.
5. Select the model at the knee point of the error–complexity curve.

**Coefficient inversion.** With the structure fixed, a new field network is trained, and each coefficient function is a cubic polynomial with nonnegative parameters:

$$f_j(\theta)=s_j\sum_{k=0}^{3}c_{jk}\,q^k,\quad c_{jk}\ge 0,\quad q=\frac{\theta-\theta_{\min}}{\theta_{\max}-\theta_{\min}}\in[0,1]$$

This representation prescribes the sign, the monotonicity and the curvature direction of each coefficient function. The signs $s=(-1,+1,+1)$ follow from the Richards equation. At every training step the parameters $c_{jk}$ are obtained by bounded least squares, and the field network is then updated with the Adam optimizer. The loss function is $100\mathcal L_d+\mathcal L_{\rm PDE}$ with 2000 collocation points, 90% of which are sampled preferentially from periods when the observed water content changes rapidly.

## 4. Implementation in SoilWaDi

SoilWaDi applies the two-stage strategy of Spline-SR to all methods: **the structure is selected once, and the coefficient functions are then estimated with the structure fixed.** The components of the four methods are interchangeable:

| Component in SoilWaDi | Origin |
|---|---|
| Selector `group` | DNN-GSR, DeepGS |
| Selector `spatial_group` | Extended-DeepGS |
| Selector `spline` | Spline-SR |
| Coefficient representation `network` | DeepGS, Extended-DeepGS |
| Coefficient representation `polynomial` | Spline-SR |
| Neural operator | Based on [Song et al., 2027](https://doi.org/10.1016/j.advwatres.2026.105589) |
| Coefficient representation `bspline`, `architecture: fusion` | New in SoilWaDi |

The validation of each published method does not extend to new combinations of these components; see [verification and validation](release_validation.md). The original training sequences, such as the alternating training of DeepGS, are available as [published pipelines](history.md#running-the-published-pipelines).

**Neural operator for new rainfall.** Following the concept of [Song et al. (2027)](https://doi.org/10.1016/j.advwatres.2026.105589), the operator is constrained by the equation identified from data. It maps the rainfall and evaporation rates of one forcing interval and the water content at the sensor depths at its start to θ(z, t) within that interval. Two branch networks encode the forcing and the initial state, a trunk network encodes depth and time, and the sum of the elementwise product of their outputs determines the water content. The loss function combines the data loss at the sensor depths with the residual of the selected equation at collocation points below the evaporation layer. The coefficient functions are learned jointly with the operator. Its use and evaluation are described in the [operator guide](operator_guide.md).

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
├── grouping.py           # Grouping by θ or (z, θ), normalization
├── sparse.py             # SGTR, backward elimination, model selection
├── selection.py          # Structure-selection stage
│
│   Stage 2: coefficient inversion
├── networks.py           # Field and coefficient networks
├── pinn.py               # Field reconstruction and physics-informed training
├── coefficients.py       # Coefficient representations
├── bspline.py            # Differentiable B-splines
├── inversion.py          # Sign-constrained polynomial, collocation points
├── fixed_inversion.py    # Coefficient-inversion stage
│
│   Prediction under new rainfall
├── scenarios.py          # Several rainfall scenarios of one column
├── operators.py          # Neural operator and autoregressive prediction
├── operator_training.py  # Training constrained by the selected equation
├── scenario_workflow.py  # Operator workflow and the predict command
│
│   Shared
├── contracts.py          # Results passed between stages
├── artifacts.py          # Saving results and reloading models
├── provenance.py         # File hashes and run records
├── physics.py            # van Genuchten–Mualem K, D and their derivatives
├── utils.py              # Device, seeds, JSON
└── config.py, pipelines.py  # The published pipelines
```
