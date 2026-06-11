# PINN for 1D Heat Equation

## Overview

This repository contains a PyTorch implementation of a Physics-Informed Neural Network for the one-dimensional heat equation.

The goal is to approximate the temperature field `u(x, t)` in a thin rod using sparse and noisy observations. The model takes position `x` and time `t` as input and predicts the temperature value `u`.

The solution uses both measured data and the physical equation that describes heat diffusion.

## Problem statement

The temperature in the rod is represented by a function:

```math
u(x, t)
```

where `x` is the position and `t` is time. Both variables are defined on the normalized domain:

```math
x \in [0, 1], \quad t \in [0, 1]
```

The process is governed by the one-dimensional heat equation:

```math
\frac{\partial u}{\partial t}
=
\alpha
\frac{\partial^2 u}{\partial x^2}
```

where `alpha` is the thermal diffusivity coefficient.

The available data are incomplete. The temperature measurements are noisy, the boundary conditions are only partially given, and the initial condition is available only at a small number of points. The value of `alpha` is also approximate.

Because of this, the problem cannot be treated as simple interpolation. The model has to approximate a continuous temperature field while remaining consistent with the underlying physical equation.

## Task

The task is to train a neural network that predicts temperature values for given coordinates `(x, t)`.

The final output is a `submission.csv` file with predictions for all points from `test_points.csv`.

Required format:

```csv
id,u
0,0.7523
1,0.4891
2,0.6234
```

## Method

The solution uses a Physics-Informed Neural Network.

The neural network approximates:

```math
u = f_\theta(x, t)
```

The physical constraint is based on the heat equation:

```math
u_t = \alpha u_{xx}
```

The PDE residual is:

```math
r(x,t) = u_t - \alpha u_{xx}
```

The derivatives are computed with PyTorch automatic differentiation.

The total loss combines data fitting, boundary conditions, initial conditions, the physics residual, and regularization for `alpha`:

```math
L =
L_{data}
+
\lambda_{bc} L_{boundary}
+
\lambda_{ic} L_{initial}
+
\lambda_{physics} L_{physics}
+
L_{\alpha}
```

The coefficient `alpha` is initialized from `constants.json`. Since the provided value is approximate, it is allowed to be optimized during training.

## Data

The code expects the following files:

| File                     | Description                                    |
| ------------------------ | ---------------------------------------------- |
| `train_measurements.csv` | Noisy temperature measurements                 |
| `boundary_partial.csv`   | Partial boundary condition values              |
| `initial_sparse.csv`     | Sparse initial condition values                |
| `test_points.csv`        | Coordinates for prediction                     |
| `constants.json`         | Approximate value of `alpha` and domain bounds |

The data files should be placed in the same directory as `solution.py`, or the directory should be passed through `--data_dir`.

## Training

Install dependencies:

```bash
pip install -r requirements.txt
```

or manually:

```bash
pip install numpy pandas torch matplotlib
```

Run training:

```bash
python solution.py --data_dir . --epochs 6000 --output submission.csv
```

Run training and save plots:

```bash
python solution.py --data_dir . --epochs 6000 --plots --output submission.csv
```

Force CPU execution:

```bash
python solution.py --data_dir . --cpu
```

## Results

The model produces a continuous approximation of the temperature field and generates predictions in the required submission format.

Training loss:

![Training loss](figures/loss_curve.png)

Predicted temperature field:

![Predicted temperature field](figures/predicted_field.png)

If the image files have different names, update the paths above.

## Output
After training, the script creates `submission.csv`:

```csv
id,u
```

The `id` column contains the test point identifier.

The `u` column contains the predicted temperature.

## License

This project is licensed under the MIT License.
