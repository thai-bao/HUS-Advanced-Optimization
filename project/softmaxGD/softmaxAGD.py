import numpy as np
import time

def to_one_hot(y, K):
    """Mã hóa nhãn y (0, 1, ..., K-1) thành ma trận One-Hot N x K."""
    N = len(y)
    Y_onehot = np.zeros((N, K))
    Y_onehot[np.arange(N), y] = 1.0
    return Y_onehot


def softmax(Z):
    """Hàm Softmax tính xác xuất cho từng lớp (kích thước N x K).

    Trừ np.max(Z) để đảm bảo ổn định số học (tránh tràn số exp).
    """
    exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def softmax_loss(W, X, Y_onehot, alpha=0.01):
    """Hàm mục tiêu Cross-Entropy đa lớp + Hiệu chỉnh Ridge (L2 penalty).

    - W: Ma trận trọng số (d x K)
    - X: Ma trận đặc trưng (N x d)
    - Y_onehot: Nhãn dạng One-Hot (N x K)
    - alpha: Hệ số hiệu chỉnh Ridge
    """
    N = X.shape[0]
    P = softmax(X @ W)

    # Thêm 1e-15 để tránh lỗi log(0) khi tính toán
    cross_entropy = -np.mean(np.sum(Y_onehot * np.log(P + 1e-15), axis=1))
    ridge_penalty = (alpha / 2.0) * np.sum(W**2)

    return cross_entropy + ridge_penalty


def softmax_gradient(W, X, Y_onehot, alpha=0.01):
    """Tính Gradient của hàm Softmax Loss theo ma trận trọng số W (d x K).

    Công thức: grad = (1/N) * X^T * (P - Y) + alpha * W
    """
    N = X.shape[0]
    P = softmax(X @ W)

    grad = (1.0 / N) * (X.T @ (P - Y_onehot)) + alpha * W
    return grad

def backtracking_line_search(
    W, X, Y_onehot, grad, alpha=0.01, t0=1.0, shrink=0.5, c1=1e-4
):
    """Tìm độ dài bước t sao cho thỏa mãn điều kiện Armijo giảm đủ hàm loss."""
    t = t0
    f0 = softmax_loss(W, X, Y_onehot, alpha)
    # Hướng đi là ngược chiều gradient (direction = -grad)
    slope = -np.sum(grad * grad)

    while True:
        W_new = W - t * grad
        f_new = softmax_loss(W_new, X, Y_onehot, alpha)

        if f_new <= f0 + c1 * t * slope:
            return t

        t *= shrink
        if t < 1e-10:  # Tránh vòng lặp vô tận nếu bước quá nhỏ
            break

    return t

def softmax_gradient_descent_agd(
    X,
    y,
    K,
    alpha=0.01,
    step_mode="backtracking",
    lr=0.1,
    max_iter=150,
    tol=1e-6,
):
    """Same as before but using Nesterov's Accelerated Gradient (AGD)."""
    N, d = X.shape
    Y_onehot = to_one_hot(y, K)

    W = np.zeros((d, K))       # W_k
    W_prev = np.zeros((d, K))  # W_{k-1}, needed for momentum term
    t_k = 1.0                  # momentum sequence, t_1 = 1

    history = {"loss": [], "grad_norm": [], "time": []}
    start_time = time.time()

    print(f"--- Bắt đầu AGD (Nesterov, {step_mode.upper()}, alpha={alpha}) ---")

    for it in range(max_iter):
        # 1) Extrapolation / look-ahead point
        beta = (t_k - 1) / ((1 + np.sqrt(1 + 4 * t_k**2)) / 2)  # see t_next below; compute properly
        t_next = (1 + np.sqrt(1 + 4 * t_k**2)) / 2
        beta = (t_k - 1) / t_next
        Y_pt = W + beta * (W - W_prev)   # <-- the "look-ahead" point

        # 2) Loss/grad tracked at W (for reporting), but gradient STEP uses Y_pt
        loss_val = softmax_loss(W, X, Y_onehot, alpha)
        grad_val = softmax_gradient(W, X, Y_onehot, alpha)   # for stopping criterion / logging
        grad_at_Y = softmax_gradient(Y_pt, X, Y_onehot, alpha)  # <-- gradient computed at Y_pt, not W

        grad_norm = np.linalg.norm(grad_val)
        history["loss"].append(loss_val)
        history["grad_norm"].append(grad_norm)
        history["time"].append(time.time() - start_time)

        if grad_norm < tol:
            print(f"Hội tụ sớm tại vòng lặp thứ {it}")
            break

        # 3) Step size: backtracking line search should also be evaluated at Y_pt
        if step_mode == "fixed":
            step = lr
        elif step_mode == "backtracking":
            step = backtracking_line_search(Y_pt, X, Y_onehot, grad_at_Y, alpha)
        else:
            raise ValueError("step_mode phải là 'fixed' hoặc 'backtracking'")

        # 4) Update: new W is Y_pt moved along its own gradient
        W_new = Y_pt - step * grad_at_Y

        # 5) Roll state forward
        W_prev = W
        W = W_new
        t_k = t_next

        if (it + 1) % 20 == 0 or it == 0:
            print(
                f"Iteration {it+1:3d}/{max_iter} | Loss: {loss_val:.6f} | ||Grad||: {grad_norm:.6f} | Step: {step:.5f}"
            )

    return W, history