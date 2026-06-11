
# solution.py
# PINN for 1D heat equation:
#     u_t = alpha * u_xx
# The script reads CSV/JSON from the data folder, trains the neural network, and creates submission.csv.
#
# Run:
#     python solution.py --data_dir . --epochs 6000 --output submission.csv
#
# Files in data_dir:
#     train_measurements.csv, boundary_partial.csv, initial_sparse.csv,
#     test_points.csv, constants.json

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# -----------------------------
# 1. Utilities
# -----------------------------

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For reproducibility; can be removed for maximum speed.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def to_tensor(values, device: torch.device, requires_grad: bool = False) -> torch.Tensor:
    """Converts an array/Series into a float32 tensor of shape [N, 1]."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return torch.tensor(arr, dtype=torch.float32, device=device, requires_grad=requires_grad)


def read_csv_checked(path: str, required_columns) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"File {path} is missing columns: {missing}. Available columns: {list(df.columns)}")
    return df


def find_alpha_in_json(obj) -> float:
    """Looks for alpha in constants.json even if the key is named slightly differently."""
    candidate_keys = {
        "alpha", "alpha_approx", "alpha0", "diffusivity", "thermal_diffusivity",
        "thermal_diffusivity_approx", "a"
    }

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if str(k).lower() in candidate_keys and isinstance(v, (int, float)):
                    return float(v)
            for v in x.values():
                found = walk(v)
                if found is not None:
                    return found
        elif isinstance(x, list):
            for v in x:
                found = walk(v)
                if found is not None:
                    return found
        return None

    alpha = walk(obj)
    if alpha is None:
        raise ValueError(
            "Could not find alpha in constants.json. "
            "Rename the key to 'alpha' or update find_alpha_in_json() function."
        )
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got: {alpha}")
    return alpha


@dataclass
class TensorData:
    train_df: pd.DataFrame
    boundary_df: pd.DataFrame
    initial_df: pd.DataFrame
    test_df: pd.DataFrame

    x_data: torch.Tensor
    t_data: torch.Tensor
    u_data: torch.Tensor

    x_bc: torch.Tensor
    t_bc: torch.Tensor
    u_bc: torch.Tensor

    x_ic: torch.Tensor
    t_ic: torch.Tensor
    u_ic: torch.Tensor

    alpha0: float


def load_data(data_dir: str, device: torch.device) -> TensorData:
    train_path = os.path.join(data_dir, "train_measurements.csv")
    bc_path = os.path.join(data_dir, "boundary_partial.csv")
    ic_path = os.path.join(data_dir, "initial_sparse.csv")
    test_path = os.path.join(data_dir, "test_points.csv")
    constants_path = os.path.join(data_dir, "constants.json")

    train_df = read_csv_checked(train_path, ["x", "t", "u"])
    boundary_df = read_csv_checked(bc_path, ["x", "t", "u"])
    initial_df = read_csv_checked(ic_path, ["x", "t", "u"])
    test_df = read_csv_checked(test_path, ["id", "x", "t"])

    if not os.path.exists(constants_path):
        raise FileNotFoundError(f"File not found: {constants_path}")
    with open(constants_path, "r", encoding="utf-8") as f:
        constants = json.load(f)
    alpha0 = find_alpha_in_json(constants)

    data = TensorData(
        train_df=train_df,
        boundary_df=boundary_df,
        initial_df=initial_df,
        test_df=test_df,

        x_data=to_tensor(train_df["x"], device),
        t_data=to_tensor(train_df["t"], device),
        u_data=to_tensor(train_df["u"], device),

        x_bc=to_tensor(boundary_df["x"], device),
        t_bc=to_tensor(boundary_df["t"], device),
        u_bc=to_tensor(boundary_df["u"], device),

        x_ic=to_tensor(initial_df["x"], device),
        t_ic=to_tensor(initial_df["t"], device),
        u_ic=to_tensor(initial_df["u"], device),

        alpha0=alpha0,
    )

    print("Data loaded:")
    print(f"  train_measurements: {train_df.shape}")
    print(f"  boundary_partial:   {boundary_df.shape}")
    print(f"  initial_sparse:     {initial_df.shape}")
    print(f"  test_points:        {test_df.shape}")
    print(f"  alpha from constants: {alpha0:.8g}")
    print()
    return data


# -----------------------------
# 2. PINN Model
# -----------------------------

class HeatNet(nn.Module):
    """
    MLP: input (x, t), output u(x, t).
    Tanh is better than ReLU for PINN because smooth 1st and 2nd derivatives are required.
    """
    def __init__(self, hidden_size: int = 128, num_layers: int = 5):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        layers = []
        in_features = 2
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.Tanh())
            in_features = hidden_size
        layers.append(nn.Linear(hidden_size, 1))

        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            gain = nn.init.calculate_gain("tanh")
            nn.init.xavier_normal_(module.weight, gain=gain)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Map domain [0, 1] approximately to [-1, 1], which usually facilitates training.
        xt = torch.cat([2.0 * x - 1.0, 2.0 * t - 1.0], dim=1)
        return self.net(xt)


class HeatPINN(nn.Module):
    """Network + alpha parameter. alpha can be trained because its initial value is approximate."""
    def __init__(self, alpha0: float, hidden_size: int = 128, num_layers: int = 5, train_alpha: bool = True):
        super().__init__()
        self.net = HeatNet(hidden_size=hidden_size, num_layers=num_layers)
        self.alpha0 = float(alpha0)
        if train_alpha:
            self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha0), dtype=torch.float32))
        else:
            self.register_buffer("log_alpha", torch.tensor(math.log(alpha0), dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        # exp ensures alpha > 0
        return torch.exp(self.log_alpha)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(x, t)


# -----------------------------
# 3. Loss Functions
# -----------------------------

def mse_loss(model: nn.Module, x: torch.Tensor, t: torch.Tensor, u_true: torch.Tensor) -> torch.Tensor:
    u_pred = model(x, t)
    return torch.mean((u_pred - u_true) ** 2)


def loss_physics(model: HeatPINN, n_col: int, device: torch.device) -> torch.Tensor:
    """
    PDE residual: u_t - alpha * u_xx.
    Collocation points are resampled at each epoch.
    """
    x_col = torch.rand(n_col, 1, device=device, requires_grad=True)
    t_col = torch.rand(n_col, 1, device=device, requires_grad=True)

    u = model(x_col, t_col)
    ones_u = torch.ones_like(u)

    du_dt = torch.autograd.grad(
        outputs=u,
        inputs=t_col,
        grad_outputs=ones_u,
        create_graph=True,
        retain_graph=True,
    )[0]

    du_dx = torch.autograd.grad(
        outputs=u,
        inputs=x_col,
        grad_outputs=ones_u,
        create_graph=True,
        retain_graph=True,
    )[0]

    d2u_dx2 = torch.autograd.grad(
        outputs=du_dx,
        inputs=x_col,
        grad_outputs=torch.ones_like(du_dx),
        create_graph=True,
        retain_graph=True,
    )[0]

    residual = du_dt - model.alpha * d2u_dx2
    return torch.mean(residual ** 2)


def total_loss(
    model: HeatPINN,
    data: TensorData,
    device: torch.device,
    epoch: int,
    n_col: int,
    lambda_bc: float,
    lambda_ic: float,
    lambda_phys: float,
    physics_ramp_epochs: int,
    alpha_reg: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    l_data = mse_loss(model, data.x_data, data.t_data, data.u_data)
    l_bc = mse_loss(model, data.x_bc, data.t_bc, data.u_bc)
    l_ic = mse_loss(model, data.x_ic, data.t_ic, data.u_ic)
    l_phys = loss_physics(model, n_col=n_col, device=device)

    # Gradually scale up physics loss to prevent the network from getting stuck early on.
    if physics_ramp_epochs > 0:
        phys_factor = min(1.0, epoch / physics_ramp_epochs)
    else:
        phys_factor = 1.0
    effective_lambda_phys = lambda_phys * phys_factor

    # Alpha regularization: allow adjustment but prevent it from drifting too far from the baseline constant.
    alpha_rel_error = (model.alpha - data.alpha0) / data.alpha0
    l_alpha = alpha_rel_error ** 2

    loss = (
        l_data
        + lambda_bc * l_bc
        + lambda_ic * l_ic
        + effective_lambda_phys * l_phys
        + alpha_reg * l_alpha
    )

    parts = {
        "total": float(loss.detach().cpu()),
        "data": float(l_data.detach().cpu()),
        "bc": float(l_bc.detach().cpu()),
        "ic": float(l_ic.detach().cpu()),
        "phys": float(l_phys.detach().cpu()),
        "lambda_phys_eff": float(effective_lambda_phys),
        "alpha": float(model.alpha.detach().cpu()),
        "alpha_reg": float(l_alpha.detach().cpu()),
    }
    return loss, parts


# -----------------------------
# 4. Submission and Plots
# -----------------------------

def generate_submission(model: HeatPINN, test_df: pd.DataFrame, device: torch.device, output_csv: str) -> None:
    model.eval()
    x_test = to_tensor(test_df["x"], device, requires_grad=False)
    t_test = to_tensor(test_df["t"], device, requires_grad=False)

    preds = []
    batch_size = 8192
    with torch.no_grad():
        for start in range(0, len(test_df), batch_size):
            end = start + batch_size
            u_pred = model(x_test[start:end], t_test[start:end])
            preds.append(u_pred.detach().cpu().numpy().reshape(-1))
    u = np.concatenate(preds, axis=0)

    submission = pd.DataFrame({
        "id": test_df["id"].values,
        "u": u,
    })
    submission.to_csv(output_csv, index=False)
    print(f"Submission saved: {output_csv}")
    print(submission.head())


def save_loss_plot(history: list, path: str) -> None:
    try:
        import matplotlib.pyplot as plt

        df = pd.DataFrame(history)
        plt.figure(figsize=(9, 5))
        plt.plot(df["epoch"], df["total"], label="total")
        plt.plot(df["epoch"], df["data"], label="data", alpha=0.8)
        plt.plot(df["epoch"], df["bc"], label="boundary", alpha=0.8)
        plt.plot(df["epoch"], df["ic"], label="initial", alpha=0.8)
        plt.plot(df["epoch"], df["phys"], label="physics", alpha=0.8)
        plt.yscale("log")
        plt.xlabel("epoch")
        plt.ylabel("loss, log scale")
        plt.title("PINN training losses")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        print(f"Loss plot saved: {path}")
    except Exception as e:
        print(f"Failed to save loss plot: {e}")


def save_prediction_plot(model: HeatPINN, device: torch.device, path: str, grid_size: int = 100) -> None:
    try:
        import matplotlib.pyplot as plt

        x = np.linspace(0, 1, grid_size, dtype=np.float32)
        t = np.linspace(0, 1, grid_size, dtype=np.float32)
        X, T = np.meshgrid(x, t)

        x_ten = to_tensor(X.reshape(-1), device)
        t_ten = to_tensor(T.reshape(-1), device)
        model.eval()
        with torch.no_grad():
            U = model(x_ten, t_ten).detach().cpu().numpy().reshape(grid_size, grid_size)

        plt.figure(figsize=(7, 5))
        plt.contourf(X, T, U, levels=50)
        plt.colorbar(label="u(x,t)")
        plt.xlabel("x")
        plt.ylabel("t")
        plt.title("Predicted temperature field")
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        print(f"Predicted field plot saved: {path}")
    except Exception as e:
        print(f"Failed to save prediction plot: {e}")


# -----------------------------
# 5. Training
# -----------------------------

def train(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")

    data = load_data(args.data_dir, device=device)

    model = HeatPINN(
        alpha0=data.alpha0,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        train_alpha=not args.fix_alpha,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * args.eta_min_factor,
    )

    history = []
    best_loss = float("inf")
    best_state = None

    print("Starting training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        loss, parts = total_loss(
            model=model,
            data=data,
            device=device,
            epoch=epoch,
            n_col=args.n_col,
            lambda_bc=args.lambda_bc,
            lambda_ic=args.lambda_ic,
            lambda_phys=args.lambda_phys,
            physics_ramp_epochs=args.physics_ramp_epochs,
            alpha_reg=args.alpha_reg,
        )

        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()
        scheduler.step()

        parts["epoch"] = epoch
        parts["lr"] = scheduler.get_last_lr()[0]
        history.append(parts)

        # Save the best state based on the current total loss.
        if parts["total"] < best_loss:
            best_loss = parts["total"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % args.print_every == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:5d}/{args.epochs} | "
                f"L={parts['total']:.6e} | "
                f"data={parts['data']:.3e} bc={parts['bc']:.3e} ic={parts['ic']:.3e} "
                f"phys={parts['phys']:.3e} | "
                f"λphys={parts['lambda_phys_eff']:.3g} | "
                f"alpha={parts['alpha']:.6g} | lr={parts['lr']:.2e}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    os.makedirs(args.out_dir, exist_ok=True)
    output_csv = args.output
    if not os.path.isabs(output_csv):
        output_csv = os.path.join(args.out_dir, output_csv)

    generate_submission(model, data.test_df, device=device, output_csv=output_csv)

    model_path = os.path.join(args.out_dir, "pinn_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "alpha0": data.alpha0,
        "alpha_trained": float(model.alpha.detach().cpu()),
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "args": vars(args),
    }, model_path)
    print(f"Model saved: {model_path}")

    hist_path = os.path.join(args.out_dir, "training_history.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"Training history saved: {hist_path}")

    if args.plots:
        save_loss_plot(history, os.path.join(args.out_dir, "loss_curve.png"))
        save_prediction_plot(model, device, os.path.join(args.out_dir, "predicted_field.png"))

    print("Done.")


def parse_args():
    parser = argparse.ArgumentParser(description="PINN solution for 1D heat equation task")

    parser.add_argument("--data_dir", type=str, default=".", help="Folder containing CSV/JSON files")
    parser.add_argument("--out_dir", type=str, default=".", help="Folder for results")
    parser.add_argument("--output", type=str, default="submission.csv", help="Name of the final output CSV")

    parser.add_argument("--epochs", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eta_min_factor", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=5)
    parser.add_argument("--n_col", type=int, default=2048, help="Number of collocation points per epoch")

    # Loss weights. Initial conditions are usually more critical here because the initial profile is sparse.
    parser.add_argument("--lambda_bc", type=float, default=2.0)
    parser.add_argument("--lambda_ic", type=float, default=5.0)
    parser.add_argument("--lambda_phys", type=float, default=0.1)
    parser.add_argument("--physics_ramp_epochs", type=int, default=1000)
    parser.add_argument("--alpha_reg", type=float, default=0.01)
    parser.add_argument("--fix_alpha", action="store_true", help="Do not train alpha, use the exact value from constants.json")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print_every", type=int, default=500)
    parser.add_argument("--cpu", action="store_true", help="Force training on CPU")
    parser.add_argument("--plots", action="store_true", help="Save loss_curve.png and predicted_field.png")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
