# PINN for 1D Heat Equation

## Overview

This repository contains a PyTorch implementation of a Physics-Informed Neural Network for approximating the solution of the one-dimensional heat equation.

The model predicts the temperature field `u(x, t)` in a normalized domain, where `x` is the position in a rod and `t` is time. The solution is trained using sparse and noisy measurements together with the physical equation that describes heat diffusion.

## Problem

The temperature in the rod is represented as:

```math
u(x, t)
```

with:

```math
x \in [0, 1], \quad t \in [0, 1]
```

The physical process is governed by the one-dimensional heat equation:

```math
\frac{\partial u}{\partial t}
=
\alpha
\frac{\partial^2 u}{\partial x^2}
```

where `alpha` is the thermal diffusivity coefficient.

The available data are incomplete and noisy. The training measurements contain noise, the boundary conditions are only partially available, the initial condition is sparse, and the provided value of `alpha` is approximate.

Because of this, the task is not a simple interpolation problem. The model has to approximate a continuous temperature field while staying consistent with the governing physical equation.

## Task

The task is to train a neural network that receives coordinates `(x, t)` and predicts the corresponding temperature value `u`.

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

The physical constraint is introduced through the PDE residual:

```math
r(x,t) = u_t - \alpha u_{xx}
```

The derivatives `u_t` and `u_xx` are computed using PyTorch automatic differentiation.

The total loss combines measurement error, boundary condition error, initial condition error, the physics residual, and regularization for the diffusivity coefficient:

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

The coefficient `alpha` is initialized from `constants.json`. Since the provided value is approximate, the implementation allows it to be optimized during training.

## Data

The original task uses the following files:

| File                     | Description                                    |
| ------------------------ | ---------------------------------------------- |
| `train_measurements.csv` | Noisy temperature measurements                 |
| `boundary_partial.csv`   | Partial boundary condition values              |
| `initial_sparse.csv`     | Sparse initial condition values                |
| `test_points.csv`        | Coordinates for prediction                     |
| `constants.json`         | Approximate value of `alpha` and domain bounds |

The data files are not included in this repository. To run the solution, place the required CSV and JSON files in the project directory or pass their location with `--data_dir`.

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Required packages:

```text
numpy
pandas
torch
matplotlib
```

## Training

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

The trained model produces a continuous approximation of the temperature field and generates predictions in the required submission format.

Training loss:

![Training loss](figures/loss_curve.png)

Predicted temperature field:

![Predicted temperature field](figures/predicted_field.png)

## Output

After training, the script creates `submission.csv` with two columns:

```csv
id,u
```

The `id` column contains the test point identifier.

The `u` column contains the predicted temperature.

## License

This project is licensed under the MIT License.
