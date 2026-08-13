import numpy as np
import pandas as pd
from newton import mse_gradient, mse_hessian, mse_loss, newtons_method


# 1. Load the data
df = pd.read_csv("/Users/khanhcao/Documents/Science/School materials/Advanced Optimization/project/cvss_final_clean.csv")

# 2. Extract target variable y
y = df["cvss_v31_base_score"].to_numpy(dtype=float)

# 3. Drop non-feature and target columns
X_df = df.drop(columns=["cve_id", "cvss_v31_base_score"])

# 4. Handle missing values (e.g., epss_score has 1 missing value)
X_df = X_df.fillna(X_df.median(numeric_only=True))

# 5. One-Hot Encode categorical text variables and boolean columns
X_df = pd.get_dummies(X_df, drop_first=True, dtype=float)

# 6. (Optional but recommended) Add an intercept column for beta_0
X_df.insert(0, "intercept", 1.0)

# 7. Convert X to a NumPy array
X = X_df.to_numpy(dtype=float)

# 8. Run Newton's Method
beta_hat, history = newtons_method(
    X=X,
    y=y,
    loss_fn=mse_loss,
    grad_fn=mse_gradient,
    hess_fn=mse_hessian,
    alpha=0.01,
    step_mode="fixed",
    lr=0.5,
    max_iter=100000000,
    tol=1e-6,
)

print(f"Feature matrix shape X: {X.shape}")
print(f"Beta vector shape: {beta_hat.shape}")
print(f"Final MSE Loss: {history['loss'][-1]:.4f}")


total_time = history["time"][-1]
print(f"Total Newton's Method runtime: {total_time:.4f} seconds")
print("Final Beta Vector:\n", beta_hat)