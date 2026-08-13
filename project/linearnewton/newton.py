import numpy as np
import time

def mse_loss(beta, X, y, alpha=0.0):
    residual = X @ beta - y
    return np.mean(residual**2) + (alpha/2) * np.sum(beta**2)

def mse_gradient(beta, X, y, alpha=0.0):
    residual = X @ beta - y
    return (2/X.shape[0]) * (X.T @ residual) + alpha * beta

def mse_hessian(beta, X, y, alpha=0.0):
    return (2/X.shape[0]) * (X.T @ X) + alpha * np.eye(X.shape[1])

def newtons_method(X, y, loss_fn, grad_fn, hess_fn, alpha=0.01, step_mode="fixed", 
                   lr=1.0, max_iter=500, tol=1e-6):
    beta = np.zeros(X.shape[1])
    history = {"loss": [], "time": []}
    t_start = time.perf_counter()
    
    for it in range(max_iter):
        loss_val = loss_fn(beta, X, y, alpha)
        grad_val = grad_fn(beta, X, y, alpha)
        history["loss"].append(loss_val)
        history["time"].append(time.perf_counter() - t_start)
        
        if np.linalg.norm(grad_val) < tol: #tai sao lai lay chuan vector gradient lam dieu kien thay vi chuan beta(k+1) - betak
            break
            
        H = hess_fn(beta, X, y, alpha)
        direction = -np.linalg.solve(H, grad_val) #co the thu them cac cach khac
        
        if step_mode == "fixed":
            step = lr
        elif step_mode == "backtracking":
            step = backtracking_line_search(
                loss_fn, grad_val, beta, direction, X, y, alpha
            )
        beta = beta + step * direction
        
    return beta, history

def backtracking_line_search(loss_fn, grad_val, beta, direction, X, y, alpha,
    t0=1.0, shrink=0.5, c1=1e-4, max_backtrack=50):

    t = t0
    f0 = loss_fn(beta, X, y, alpha)
    slope = grad_val @ direction
    for _ in range(max_backtrack):
        if loss_fn(beta + t*direction, X, y, alpha) <= f0 + c1*t*slope:
            return t
        t *= shrink
    return t



