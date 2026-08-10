"""Objective functions for linear and softmax regression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class LinearRidgeObjective:
    """MSE + Ridge objective for linear regression."""

    X: np.ndarray
    y: np.ndarray
    l2_reg: float = 0.0

    def __post_init__(self) -> None:
        self.n_samples, self.n_features = self.X.shape
        self.Xb = np.hstack([np.ones((self.n_samples, 1)), self.X])
        self.reg_mask = np.ones(self.n_features + 1)
        self.reg_mask[0] = 0.0

    def value(self, theta: np.ndarray) -> float:
        data_term, reg_term = self.loss_components(theta)
        return data_term + reg_term

    def loss_components(self, theta: np.ndarray) -> tuple[float, float]:
        residual = self.Xb @ theta - self.y
        data_term = 0.5 * float(residual @ residual) / self.n_samples
        reg_term = 0.5 * self.l2_reg * float((theta * self.reg_mask) @ (theta * self.reg_mask))
        return data_term, reg_term

    def grad(self, theta: np.ndarray) -> np.ndarray:
        residual = self.Xb @ theta - self.y
        grad = (self.Xb.T @ residual) / self.n_samples
        grad += self.l2_reg * theta * self.reg_mask
        return grad

    def grad_batch(self, theta: np.ndarray, batch_indices: np.ndarray) -> np.ndarray:
        xb = self.Xb[batch_indices]
        yb = self.y[batch_indices]
        residual = xb @ theta - yb
        grad = (xb.T @ residual) / len(batch_indices)
        grad += self.l2_reg * theta * self.reg_mask
        return grad

    def hessian(self, _: np.ndarray) -> np.ndarray:
        h = (self.Xb.T @ self.Xb) / self.n_samples
        h += self.l2_reg * np.diag(self.reg_mask)
        return h

    def value_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        return self.value(theta), self.grad(theta)

    def predict(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        xb = np.hstack([np.ones((X.shape[0], 1)), X])
        return xb @ theta

    def closed_form_solution(self) -> np.ndarray:
        h = self.hessian(np.zeros(self.n_features + 1))
        b = (self.Xb.T @ self.y) / self.n_samples
        return np.linalg.solve(h, b)


@dataclass
class SoftmaxRidgeObjective:
    """Multinomial softmax cross-entropy + Ridge objective."""

    X: np.ndarray
    y: np.ndarray
    n_classes: int
    l2_reg: float = 0.0
    hessian_max_samples: Optional[int] = None

    def __post_init__(self) -> None:
        self.n_samples, self.n_features = self.X.shape
        self.Xb = np.hstack([np.ones((self.n_samples, 1)), self.X])
        self.d1 = self.n_features + 1
        self.reg_mask = np.ones((self.d1, self.n_classes))
        self.reg_mask[0, :] = 0.0

    def _reshape_theta(self, theta: np.ndarray) -> np.ndarray:
        return theta.reshape(self.d1, self.n_classes)

    def _logits(self, theta: np.ndarray, Xb: Optional[np.ndarray] = None) -> np.ndarray:
        w = self._reshape_theta(theta)
        xb = self.Xb if Xb is None else Xb
        z = xb @ w
        z -= z.max(axis=1, keepdims=True)
        return z

    def _proba_from_logits(self, z: np.ndarray) -> np.ndarray:
        ez = np.exp(z)
        return ez / ez.sum(axis=1, keepdims=True)

    def value(self, theta: np.ndarray) -> float:
        data_term, reg_term = self.loss_components(theta)
        return data_term + reg_term

    def loss_components(self, theta: np.ndarray) -> tuple[float, float]:
        z = self._logits(theta)
        p = self._proba_from_logits(z)
        logp = np.log(np.clip(p, 1.0e-15, 1.0))
        data_term = -float(logp[np.arange(self.n_samples), self.y].mean())

        w = self._reshape_theta(theta)
        reg_term = 0.5 * self.l2_reg * float((w * self.reg_mask * w).sum())
        return data_term, reg_term

    def grad(self, theta: np.ndarray) -> np.ndarray:
        z = self._logits(theta)
        p = self._proba_from_logits(z)
        y_onehot = np.zeros_like(p)
        y_onehot[np.arange(self.n_samples), self.y] = 1.0

        grad_w = (self.Xb.T @ (p - y_onehot)) / self.n_samples
        w = self._reshape_theta(theta)
        grad_w += self.l2_reg * w * self.reg_mask
        return grad_w.reshape(-1)

    def grad_batch(self, theta: np.ndarray, batch_indices: np.ndarray) -> np.ndarray:
        xb = self.Xb[batch_indices]
        yb = self.y[batch_indices]
        z = self._logits(theta, xb)
        p = self._proba_from_logits(z)

        y_onehot = np.zeros_like(p)
        y_onehot[np.arange(len(batch_indices)), yb] = 1.0
        grad_w = (xb.T @ (p - y_onehot)) / len(batch_indices)

        w = self._reshape_theta(theta)
        grad_w += self.l2_reg * w * self.reg_mask
        return grad_w.reshape(-1)

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        z = self._logits(theta)
        p = self._proba_from_logits(z)

        if self.hessian_max_samples is not None and self.hessian_max_samples < self.n_samples:
            idx = np.linspace(0, self.n_samples - 1, self.hessian_max_samples, dtype=int)
            x_used = self.Xb[idx]
            p_used = p[idx]
            n_used = len(idx)
        else:
            x_used = self.Xb
            p_used = p
            n_used = self.n_samples

        dim = self.d1 * self.n_classes
        h = np.zeros((dim, dim))

        for xi, pi in zip(x_used, p_used):
            s = np.diag(pi) - np.outer(pi, pi)
            h += np.kron(s, np.outer(xi, xi))

        h /= n_used

        reg_diag = self.l2_reg * self.reg_mask.reshape(-1)
        h += np.diag(reg_diag)
        return h

    def value_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        return self.value(theta), self.grad(theta)

    def predict_proba(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        xb = np.hstack([np.ones((X.shape[0], 1)), X])
        z = self._logits(theta, xb)
        return self._proba_from_logits(z)

    def predict(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(theta, X).argmax(axis=1)
