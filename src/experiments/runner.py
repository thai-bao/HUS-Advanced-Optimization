"""End-to-end experiment runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

from src.data.preprocess import DatasetBundle, load_and_prepare_dataset
from src.experiments.baselines import (
    run_sklearn_regression_baselines,
    run_sklearn_softmax_baseline,
)
from src.experiments.metrics import classification_metrics, regression_metrics
from src.models.objectives import LinearRidgeObjective, SoftmaxRidgeObjective
from src.optim.agd import accelerated_gradient_descent
from src.optim.gd import gradient_descent
from src.optim.ista import ista
from src.optim.newton import newton_method
from src.optim.sgd import stochastic_gradient_descent
from src.optim.types import OptimizeResult
from src.utils.plotting import plot_histories
from src.utils.seed import set_seed


@dataclass
class RunArtifacts:
    regression_results: pd.DataFrame
    classification_results: pd.DataFrame
    lasso_coefficients: pd.DataFrame


def _load_config(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _maybe_standardize(bundle: DatasetBundle, enabled: bool) -> DatasetBundle:
    if not enabled:
        return bundle

    scaler = StandardScaler()
    x_train = scaler.fit_transform(bundle.X_train)
    x_val = scaler.transform(bundle.X_val)
    x_test = scaler.transform(bundle.X_test)

    return DatasetBundle(
        X_train=x_train,
        X_val=x_val,
        X_test=x_test,
        y_reg_train=bundle.y_reg_train,
        y_reg_val=bundle.y_reg_val,
        y_reg_test=bundle.y_reg_test,
        y_cls_train=bundle.y_cls_train,
        y_cls_val=bundle.y_cls_val,
        y_cls_test=bundle.y_cls_test,
        feature_names=bundle.feature_names,
        class_names=bundle.class_names,
    )


def _ls_kwargs(cfg: dict[str, Any]) -> dict[str, float]:
    return {
        "ls_alpha": cfg["optimizers"]["line_search"]["alpha"],
        "ls_beta": cfg["optimizers"]["line_search"]["beta"],
        "ls_min_step": cfg["optimizers"]["line_search"]["min_step"],
    }


def _cost_components(objective: Any, theta: np.ndarray) -> tuple[float, float]:
    if hasattr(objective, "loss_components"):
        data_loss, reg_penalty = objective.loss_components(theta)
        return float(data_loss), float(reg_penalty)
    return np.nan, np.nan


def _result_row(
    name: str,
    result: OptimizeResult,
    metric_values: dict[str, float],
    objective: Any,
    theta: np.ndarray,
) -> dict[str, Any]:
    data_loss, reg_penalty = _cost_components(objective, theta)
    row = {
        "method": name,
        "n_iter": result.n_iter,
        "converged": result.converged,
        "final_training_cost": result.history.objective[-1] if result.history.objective else np.nan,
        "final_data_loss": data_loss,
        "final_reg_penalty": reg_penalty,
        "final_grad_norm": result.history.grad_norm[-1] if result.history.grad_norm else np.nan,
    }
    row.update(metric_values)
    return row


def _run_linear_suite(bundle: DatasetBundle, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, list[float]], np.ndarray]:
    l2_reg = cfg["models"]["linear"]["l2_reg"]
    ls_kwargs = _ls_kwargs(cfg)
    gd_cfg = cfg["optimizers"]["gd"]
    sgd_cfg = cfg["optimizers"]["sgd"]
    agd_cfg = cfg["optimizers"]["agd"]
    newton_cfg = cfg["optimizers"]["newton"]

    objective = LinearRidgeObjective(bundle.X_train, bundle.y_reg_train, l2_reg=l2_reg)
    theta0 = np.zeros(bundle.X_train.shape[1] + 1)

    outcomes: list[dict[str, Any]] = []
    histories: dict[str, list[float]] = {}

    run_specs = [
        ("GD-fixed", gradient_descent, {**gd_cfg, "line_search": "fixed"}),
        ("GD-backtracking", gradient_descent, {**gd_cfg, "line_search": "backtracking"}),
        ("AGD-fixed", accelerated_gradient_descent, {**agd_cfg, "line_search": "fixed"}),
        ("AGD-backtracking", accelerated_gradient_descent, {**agd_cfg, "line_search": "backtracking"}),
        ("Newton-fixed", newton_method, {**newton_cfg, "line_search": "fixed"}),
        ("Newton-backtracking", newton_method, {**newton_cfg, "line_search": "backtracking"}),
    ]

    for name, solver, solver_cfg in run_specs:
        if solver is newton_method:
            result = solver(
                x0=theta0,
                value_fn=objective.value,
                grad_fn=objective.grad,
                hess_fn=objective.hessian,
                **solver_cfg,
                **ls_kwargs,
            )
        else:
            result = solver(
                x0=theta0,
                value_fn=objective.value,
                grad_fn=objective.grad,
                **solver_cfg,
                **ls_kwargs,
            )

        pred = objective.predict(result.x, bundle.X_test)
        metrics = regression_metrics(bundle.y_reg_test, pred)
        outcomes.append(_result_row(name, result, metrics, objective, result.x))
        histories[name] = result.history.objective

    sgd_result = stochastic_gradient_descent(
        x0=theta0,
        value_fn=objective.value,
        grad_batch_fn=objective.grad_batch,
        n_samples=bundle.X_train.shape[0],
        **sgd_cfg,
        seed=cfg["project"]["seed"],
    )
    sgd_pred = objective.predict(sgd_result.x, bundle.X_test)
    sgd_metrics = regression_metrics(bundle.y_reg_test, sgd_pred)
    outcomes.append(_result_row("SGD-mini-batch", sgd_result, sgd_metrics, objective, sgd_result.x))
    histories["SGD-mini-batch"] = sgd_result.history.objective

    closed_form_theta = objective.closed_form_solution()
    closed_pred = objective.predict(closed_form_theta, bundle.X_test)
    closed_metrics = regression_metrics(bundle.y_reg_test, closed_pred)
    closed_data_loss, closed_reg_penalty = _cost_components(objective, closed_form_theta)
    outcomes.append(
        {
            "method": "ClosedForm-Ridge",
            "n_iter": 1,
            "converged": True,
            "final_training_cost": objective.value(closed_form_theta),
            "final_data_loss": closed_data_loss,
            "final_reg_penalty": closed_reg_penalty,
            "final_grad_norm": float(np.linalg.norm(objective.grad(closed_form_theta))),
            **closed_metrics,
        }
    )

    sklearn_preds = run_sklearn_regression_baselines(
        X_train=bundle.X_train,
        y_train=bundle.y_reg_train,
        X_test=bundle.X_test,
        l2_reg=l2_reg,
    )
    for model_name, pred in sklearn_preds.items():
        m = regression_metrics(bundle.y_reg_test, pred)
        outcomes.append(
            {
                "method": f"sklearn-{model_name}",
                "n_iter": np.nan,
                "converged": True,
                "final_training_cost": np.nan,
                "final_data_loss": np.nan,
                "final_reg_penalty": np.nan,
                "final_grad_norm": np.nan,
                **m,
            }
        )

    # Lasso extension using ISTA.
    ista_result = ista(
        x0=theta0,
        smooth_value_fn=LinearRidgeObjective(bundle.X_train, bundle.y_reg_train, l2_reg=0.0).value,
        smooth_grad_fn=LinearRidgeObjective(bundle.X_train, bundle.y_reg_train, l2_reg=0.0).grad,
        l1_reg=cfg["models"]["linear"]["l1_reg"],
        max_iter=max(300, gd_cfg["max_iter"]),
        tol=gd_cfg["tol"],
        step_size=gd_cfg["step_size"],
        line_search=gd_cfg.get("line_search", "fixed"),
        **ls_kwargs,
    )
    ista_pred = objective.predict(ista_result.x, bundle.X_test)
    ista_metrics = regression_metrics(bundle.y_reg_test, ista_pred)
    outcomes.append(_result_row("ISTA-Lasso", ista_result, ista_metrics, objective, ista_result.x))
    histories["ISTA-Lasso"] = ista_result.history.objective

    result_df = pd.DataFrame(outcomes).sort_values(by="rmse", ascending=True)
    return result_df, histories, ista_result.x


def _run_softmax_suite(bundle: DatasetBundle, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    l2_reg = cfg["models"]["softmax"]["l2_reg"]
    ls_kwargs = _ls_kwargs(cfg)
    gd_cfg = cfg["optimizers"]["gd"]
    sgd_cfg = cfg["optimizers"]["sgd"]
    agd_cfg = cfg["optimizers"]["agd"]
    newton_cfg = cfg["optimizers"]["newton"]

    objective = SoftmaxRidgeObjective(
        X=bundle.X_train,
        y=bundle.y_cls_train,
        n_classes=len(bundle.class_names),
        l2_reg=l2_reg,
        hessian_max_samples=min(8000, bundle.X_train.shape[0]),
    )

    d1 = bundle.X_train.shape[1] + 1
    k = len(bundle.class_names)
    theta0 = np.zeros(d1 * k)

    outcomes: list[dict[str, Any]] = []
    histories: dict[str, list[float]] = {}

    run_specs = [
        ("GD-fixed", gradient_descent, {**gd_cfg, "line_search": "fixed"}),
        ("GD-backtracking", gradient_descent, {**gd_cfg, "line_search": "backtracking"}),
        ("AGD-fixed", accelerated_gradient_descent, {**agd_cfg, "line_search": "fixed"}),
        ("AGD-backtracking", accelerated_gradient_descent, {**agd_cfg, "line_search": "backtracking"}),
        ("Newton-fixed", newton_method, {**newton_cfg, "line_search": "fixed"}),
        ("Newton-backtracking", newton_method, {**newton_cfg, "line_search": "backtracking"}),
    ]

    for name, solver, solver_cfg in run_specs:
        if solver is newton_method:
            result = solver(
                x0=theta0,
                value_fn=objective.value,
                grad_fn=objective.grad,
                hess_fn=objective.hessian,
                **solver_cfg,
                **ls_kwargs,
            )
        else:
            result = solver(
                x0=theta0,
                value_fn=objective.value,
                grad_fn=objective.grad,
                **solver_cfg,
                **ls_kwargs,
            )

        pred = objective.predict(result.x, bundle.X_test)
        metrics = classification_metrics(bundle.y_cls_test, pred)
        outcomes.append(_result_row(name, result, metrics, objective, result.x))
        histories[name] = result.history.objective

    sgd_result = stochastic_gradient_descent(
        x0=theta0,
        value_fn=objective.value,
        grad_batch_fn=objective.grad_batch,
        n_samples=bundle.X_train.shape[0],
        **sgd_cfg,
        seed=cfg["project"]["seed"],
    )
    sgd_pred = objective.predict(sgd_result.x, bundle.X_test)
    sgd_metrics = classification_metrics(bundle.y_cls_test, sgd_pred)
    outcomes.append(_result_row("SGD-mini-batch", sgd_result, sgd_metrics, objective, sgd_result.x))
    histories["SGD-mini-batch"] = sgd_result.history.objective

    baseline_pred = run_sklearn_softmax_baseline(
        X_train=bundle.X_train,
        y_train=bundle.y_cls_train,
        X_test=bundle.X_test,
        l2_reg=l2_reg,
    )
    baseline_metrics = classification_metrics(bundle.y_cls_test, baseline_pred)
    outcomes.append(
        {
            "method": "sklearn-LogisticRegression(multinomial)",
            "n_iter": np.nan,
            "converged": True,
            "final_training_cost": np.nan,
            "final_data_loss": np.nan,
            "final_reg_penalty": np.nan,
            "final_grad_norm": np.nan,
            **baseline_metrics,
        }
    )

    result_df = pd.DataFrame(outcomes).sort_values(by="accuracy", ascending=False)
    return result_df, histories


def run_experiments(config_path: str) -> RunArtifacts:
    """Run all optimization experiments and save outputs."""
    cfg = _load_config(config_path)
    set_seed(cfg["project"]["seed"])

    bundle = load_and_prepare_dataset(
        csv_path=cfg["data"]["csv_path"],
        test_size=cfg["project"]["test_size"],
        val_size=cfg["project"]["val_size"],
        cvss_version=cfg["data"]["cvss_version"],
        seed=cfg["project"]["seed"],
        extra_features=cfg.get("data", {}).get("extra_features", []),
    )
    bundle = _maybe_standardize(bundle, enabled=cfg["project"].get("standardize", False))

    reg_df, reg_histories, ista_theta = _run_linear_suite(bundle, cfg)
    cls_df, cls_histories = _run_softmax_suite(bundle, cfg)

    output_cfg = cfg["output"]
    table_dir = Path(output_cfg["table_dir"])
    fig_dir = Path(output_cfg["figure_dir"])
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if output_cfg.get("save_tables", True):
        reg_df.to_csv(table_dir / "regression_results.csv", index=False)
        cls_df.to_csv(table_dir / "softmax_results.csv", index=False)

        lasso_coef = pd.DataFrame(
            {
                "feature": ["bias", *bundle.feature_names],
                "coefficient": ista_theta,
                "abs_coefficient": np.abs(ista_theta),
            }
        ).sort_values(by="abs_coefficient", ascending=False)
        lasso_coef.to_csv(table_dir / "lasso_coefficients.csv", index=False)
    else:
        lasso_coef = pd.DataFrame()

    if output_cfg.get("save_figures", True):
        plot_histories(
            reg_histories,
            ylabel="Training cost J(theta)",
            title="Linear/Ridge Training Cost Convergence",
            save_path=str(fig_dir / "linear_convergence.png"),
            logy=False,
        )
        plot_histories(
            cls_histories,
            ylabel="Training cost J(theta)",
            title="Softmax/Ridge Training Cost Convergence",
            save_path=str(fig_dir / "softmax_convergence.png"),
            logy=False,
        )

    return RunArtifacts(
        regression_results=reg_df,
        classification_results=cls_df,
        lasso_coefficients=lasso_coef,
    )


def print_summary(artifacts: RunArtifacts) -> None:
    """Print top-performing methods."""
    print("\n=== Regression (top 5 by RMSE) ===")
    print(artifacts.regression_results.head(5).to_string(index=False))

    print("\n=== Softmax Classification (top 5 by Accuracy) ===")
    print(artifacts.classification_results.head(5).to_string(index=False))

    if not artifacts.lasso_coefficients.empty:
        print("\n=== Lasso (top 10 by |coef|) ===")
        print(artifacts.lasso_coefficients.head(10).to_string(index=False))
