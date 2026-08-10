"""Guided workflow that follows the step-by-step practicum document."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.data.preprocess import DatasetBundle, load_and_prepare_dataset
from src.experiments.runner import _load_config, _ls_kwargs, _maybe_standardize
from src.models.objectives import LinearRidgeObjective, SoftmaxRidgeObjective
from src.optim.agd import accelerated_gradient_descent
from src.optim.gd import gradient_descent
from src.optim.ista import ista
from src.optim.newton import newton_method
from src.optim.sgd import stochastic_gradient_descent
from src.optim.types import OptimizeResult
from src.utils.seed import set_seed


@dataclass
class GuidedArtifacts:
    gradient_check_rel_error: float
    best_setup_table: pd.DataFrame
    comparison_table: pd.DataFrame


def _pick_best(results: dict[str, OptimizeResult]) -> tuple[str, OptimizeResult]:
    finite = {
        k: v
        for k, v in results.items()
        if v.history.objective and np.isfinite(v.history.objective[-1])
    }
    if not finite:
        raise RuntimeError("No finite optimization runs were found.")
    best_key = min(finite, key=lambda k: finite[k].history.objective[-1])
    return best_key, finite[best_key]


def _check_gradient_linear(objective: LinearRidgeObjective, eps: float = 1.0e-6) -> float:
    theta0 = np.random.randn(objective.n_features + 1) * 0.01
    analytic = objective.grad(theta0)
    numeric = np.zeros_like(theta0)

    for j in range(theta0.shape[0]):
        e = np.zeros_like(theta0)
        e[j] = eps
        numeric[j] = (objective.value(theta0 + e) - objective.value(theta0 - e)) / (2.0 * eps)

    denom = max(float(np.linalg.norm(numeric)), 1.0e-15)
    return float(np.linalg.norm(analytic - numeric) / denom)


def _save_iteration_and_time_plots(
    run_dict: dict[str, OptimizeResult],
    fig_dir: Path,
    prefix: str,
) -> None:
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    global_min = min(min(result.history.objective) for result in run_dict.values() if result.history.objective)

    plt.figure(figsize=(8, 5))
    for name, result in run_dict.items():
        losses = np.array(result.history.objective)
        if losses.size == 0:
            continue
        gap = losses - global_min + 1.0e-10
        plt.plot(np.arange(1, len(gap) + 1), gap, label=name)
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Training cost gap to observed minimum")
    plt.title(f"{prefix} convergence by iteration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{prefix}_compare_iteration.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    for name, result in run_dict.items():
        losses = np.array(result.history.objective)
        times = np.array(result.history.elapsed_time)
        if losses.size == 0 or times.size == 0:
            continue
        gap = losses - global_min + 1.0e-10
        plt.plot(times, gap, label=name)
    plt.yscale("log")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Training cost gap to observed minimum")
    plt.title(f"{prefix} convergence by wall-clock time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / f"{prefix}_compare_time.png", dpi=180)
    plt.close()


def _run_lr_grid(
    objective: LinearRidgeObjective,
    theta0: np.ndarray,
    solver: Callable[..., OptimizeResult],
    base_cfg: dict[str, Any],
    ls_kwargs: dict[str, float],
    lr_grid: list[float],
    is_newton: bool,
) -> tuple[str, OptimizeResult, dict[str, OptimizeResult]]:
    runs: dict[str, OptimizeResult] = {}

    for lr in lr_grid:
        cfg = {**base_cfg, "step_size": lr, "line_search": "fixed"}
        label = f"fixed lr={lr}"
        if is_newton:
            result = solver(
                x0=theta0,
                value_fn=objective.value,
                grad_fn=objective.grad,
                hess_fn=objective.hessian,
                **cfg,
                **ls_kwargs,
            )
        else:
            result = solver(
                x0=theta0,
                value_fn=objective.value,
                grad_fn=objective.grad,
                **cfg,
                **ls_kwargs,
            )
        runs[label] = result

    best_key, best_result = _pick_best(runs)
    return best_key, best_result, runs


def run_guided_workflow(config_path: str) -> GuidedArtifacts:
    """Run the didactic workflow described in HuongDan_ThucHanh_TungBuoc.pdf."""
    cfg = _load_config(config_path)
    set_seed(cfg["project"]["seed"])

    bundle: DatasetBundle = load_and_prepare_dataset(
        csv_path=cfg["data"]["csv_path"],
        test_size=cfg["project"]["test_size"],
        val_size=cfg["project"]["val_size"],
        cvss_version=cfg["data"]["cvss_version"],
        seed=cfg["project"]["seed"],
        extra_features=cfg.get("data", {}).get("extra_features", []),
    )
    bundle = _maybe_standardize(bundle, enabled=cfg["project"].get("standardize", False))

    l2_reg_linear = cfg["models"]["linear"]["l2_reg"]
    linear_obj = LinearRidgeObjective(bundle.X_train, bundle.y_reg_train, l2_reg=l2_reg_linear)
    theta0_linear = np.zeros(bundle.X_train.shape[1] + 1)

    grad_rel_error = _check_gradient_linear(linear_obj)

    ls_kwargs = _ls_kwargs(cfg)
    gd_cfg = cfg["optimizers"]["gd"]
    agd_cfg = cfg["optimizers"]["agd"]
    newton_cfg = cfg["optimizers"]["newton"]
    sgd_cfg = cfg["optimizers"]["sgd"]

    lr_grid = cfg.get("guided", {}).get("lr_grid", [1.0e-3, 1.0e-2, 1.0e-1, 1.0, 2.0])

    gd_best_key, gd_best, gd_grid_runs = _run_lr_grid(
        objective=linear_obj,
        theta0=theta0_linear,
        solver=gradient_descent,
        base_cfg=gd_cfg,
        ls_kwargs=ls_kwargs,
        lr_grid=lr_grid,
        is_newton=False,
    )
    agd_best_key, agd_best, agd_grid_runs = _run_lr_grid(
        objective=linear_obj,
        theta0=theta0_linear,
        solver=accelerated_gradient_descent,
        base_cfg=agd_cfg,
        ls_kwargs=ls_kwargs,
        lr_grid=lr_grid,
        is_newton=False,
    )
    newton_best_key, newton_best, newton_grid_runs = _run_lr_grid(
        objective=linear_obj,
        theta0=theta0_linear,
        solver=newton_method,
        base_cfg=newton_cfg,
        ls_kwargs=ls_kwargs,
        lr_grid=lr_grid,
        is_newton=True,
    )

    sgd_run = stochastic_gradient_descent(
        x0=theta0_linear,
        value_fn=linear_obj.value,
        grad_batch_fn=linear_obj.grad_batch,
        n_samples=bundle.X_train.shape[0],
        **sgd_cfg,
        seed=cfg["project"]["seed"],
    )

    gd_bt = gradient_descent(
        x0=theta0_linear,
        value_fn=linear_obj.value,
        grad_fn=linear_obj.grad,
        **{**gd_cfg, "line_search": "backtracking"},
        **ls_kwargs,
    )
    agd_bt = accelerated_gradient_descent(
        x0=theta0_linear,
        value_fn=linear_obj.value,
        grad_fn=linear_obj.grad,
        **{**agd_cfg, "line_search": "backtracking"},
        **ls_kwargs,
    )
    newton_bt = newton_method(
        x0=theta0_linear,
        value_fn=linear_obj.value,
        grad_fn=linear_obj.grad,
        hess_fn=linear_obj.hessian,
        **{**newton_cfg, "line_search": "backtracking"},
        **ls_kwargs,
    )

    ista_run = ista(
        x0=theta0_linear,
        smooth_value_fn=LinearRidgeObjective(bundle.X_train, bundle.y_reg_train, l2_reg=0.0).value,
        smooth_grad_fn=LinearRidgeObjective(bundle.X_train, bundle.y_reg_train, l2_reg=0.0).grad,
        l1_reg=cfg["models"]["linear"]["l1_reg"],
        max_iter=max(300, gd_cfg["max_iter"]),
        tol=gd_cfg["tol"],
        step_size=gd_cfg["step_size"],
        line_search="fixed",
        **ls_kwargs,
    )

    ridge = Ridge(alpha=l2_reg_linear)
    ridge.fit(bundle.X_train, bundle.y_reg_train)
    theta_sk = np.concatenate([[ridge.intercept_], ridge.coef_])
    sklearn_objective_on_train = linear_obj.value(theta_sk)

    best_setup_table = pd.DataFrame(
        [
            {"algorithm": "GD", "best_fixed_setup": gd_best_key, "best_final_training_cost": gd_best.history.objective[-1]},
            {"algorithm": "AGD", "best_fixed_setup": agd_best_key, "best_final_training_cost": agd_best.history.objective[-1]},
            {
                "algorithm": "Newton",
                "best_fixed_setup": newton_best_key,
                "best_final_training_cost": newton_best.history.objective[-1],
            },
        ]
    )

    comparison_runs: dict[str, OptimizeResult] = {
        "GD-best-fixed": gd_best,
        "GD-backtracking": gd_bt,
        "AGD-best-fixed": agd_best,
        "AGD-backtracking": agd_bt,
        "Newton-best-fixed": newton_best,
        "Newton-backtracking": newton_bt,
        "SGD-mini-batch": sgd_run,
        "ISTA-Lasso": ista_run,
    }

    comparison_rows = []
    for name, result in comparison_runs.items():
        if name == "ISTA-Lasso":
            final_data_loss = float(LinearRidgeObjective(bundle.X_train, bundle.y_reg_train, l2_reg=0.0).value(result.x))
            final_reg_penalty = float(cfg["models"]["linear"]["l1_reg"] * np.abs(result.x[1:]).sum())
        else:
            final_data_loss, final_reg_penalty = linear_obj.loss_components(result.x)
        comparison_rows.append(
            {
                "method": name,
                "n_iter": result.n_iter,
                "converged": result.converged,
                "final_training_cost": result.history.objective[-1],
                "final_data_loss": final_data_loss,
                "final_reg_penalty": final_reg_penalty,
                "final_grad_norm": result.history.grad_norm[-1],
                "elapsed_sec": result.history.elapsed_time[-1] if result.history.elapsed_time else np.nan,
            }
        )
    sk_data_loss, sk_reg_penalty = linear_obj.loss_components(theta_sk)
    comparison_rows.append(
        {
            "method": "sklearn-Ridge (self objective)",
            "n_iter": np.nan,
            "converged": True,
            "final_training_cost": sklearn_objective_on_train,
            "final_data_loss": sk_data_loss,
            "final_reg_penalty": sk_reg_penalty,
            "final_grad_norm": float(np.linalg.norm(linear_obj.grad(theta_sk))),
            "elapsed_sec": np.nan,
        }
    )
    comparison_table = pd.DataFrame(comparison_rows).sort_values(by="final_training_cost", ascending=True)

    output_cfg = cfg["output"]
    table_dir = Path(output_cfg["table_dir"])
    fig_dir = Path(output_cfg["figure_dir"])
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    best_setup_table.to_csv(table_dir / "guided_best_setups.csv", index=False)
    comparison_table.to_csv(table_dir / "guided_linear_comparison.csv", index=False)

    _save_iteration_and_time_plots(comparison_runs, fig_dir, prefix="guided_linear")
    _save_iteration_and_time_plots(gd_grid_runs, fig_dir, prefix="guided_gd_lr_grid")
    _save_iteration_and_time_plots(agd_grid_runs, fig_dir, prefix="guided_agd_lr_grid")
    _save_iteration_and_time_plots(newton_grid_runs, fig_dir, prefix="guided_newton_lr_grid")

    # Softmax add-on to keep the original project scope aligned with the report.
    softmax_obj = SoftmaxRidgeObjective(
        X=bundle.X_train,
        y=bundle.y_cls_train,
        n_classes=len(bundle.class_names),
        l2_reg=cfg["models"]["softmax"]["l2_reg"],
        hessian_max_samples=min(3000, bundle.X_train.shape[0]),
    )
    theta0_sm = np.zeros((bundle.X_train.shape[1] + 1) * len(bundle.class_names))
    softmax_newton = newton_method(
        x0=theta0_sm,
        value_fn=softmax_obj.value,
        grad_fn=softmax_obj.grad,
        hess_fn=softmax_obj.hessian,
        **{**newton_cfg, "line_search": "backtracking"},
        **ls_kwargs,
    )
    pd.DataFrame(
        {
            "method": ["Softmax-Newton-backtracking"],
            "final_training_cost": [softmax_newton.history.objective[-1]],
            "final_data_loss": [softmax_obj.loss_components(softmax_newton.x)[0]],
            "final_reg_penalty": [softmax_obj.loss_components(softmax_newton.x)[1]],
            "n_iter": [softmax_newton.n_iter],
            "converged": [softmax_newton.converged],
            "elapsed_sec": [softmax_newton.history.elapsed_time[-1] if softmax_newton.history.elapsed_time else np.nan],
        }
    ).to_csv(table_dir / "guided_softmax_newton.csv", index=False)

    return GuidedArtifacts(
        gradient_check_rel_error=grad_rel_error,
        best_setup_table=best_setup_table,
        comparison_table=comparison_table,
    )


def print_guided_summary(artifacts: GuidedArtifacts) -> None:
    """Print a concise summary for the guided workflow."""
    print("\n=== Guided Workflow Summary ===")
    print(f"Gradient check relative error: {artifacts.gradient_check_rel_error:.3e}")
    print("\nBest fixed-step setups from LR sweep:")
    print(artifacts.best_setup_table.to_string(index=False))
    print("\nLinear comparison (top 8 by final training cost):")
    print(artifacts.comparison_table.head(8).to_string(index=False))
