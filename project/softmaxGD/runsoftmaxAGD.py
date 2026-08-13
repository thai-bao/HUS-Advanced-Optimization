import numpy as np
import pandas as pd

from softmaxAGD import (
    backtracking_line_search,
    softmax_gradient,
    softmax_gradient_descent_agd,
    softmax_loss,
)

# 1. Load the data
df = pd.read_csv("/Users/khanhcao/Documents/Science/School materials/Advanced Optimization/project/cvss_softmax_final_clean.csv")

# 2. Extract target variable y and map severity classes to integers
severity_map = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
y = df["cvss_v31_base_severity"].map(severity_map).to_numpy(dtype=int)

# 3. Drop non-feature and target columns
X_df = df.drop(columns=["cve_id", "cvss_v31_base_severity"])

# 4. Handle missing values
X_df = X_df.fillna(X_df.median(numeric_only=True))

# 5. One-Hot Encode categorical text variables and boolean columns
X_df = pd.get_dummies(X_df, drop_first=True, dtype=float)

# 6. Add an intercept column for bias
X_df.insert(0, "intercept", 1.0)

# 7. Convert X to a NumPy array
X = X_df.to_numpy(dtype=float)

# 8. Run Gradient Descent for Softmax Regression
W_hat, history = softmax_gradient_descent_agd(
    X=X,
    y=y,
    K=5,
    alpha=0.01,
    step_mode="backtracking",
    lr=0.1,
    max_iter=250,
    tol=1e-6,
)

print(f"Feature matrix shape X: {X.shape}")
print(f"Weight matrix shape W: {W_hat.shape}")
print(f"Final Softmax Loss: {history['loss'][-1]:.4f}")

total_time = history["time"][-1]
print(f"Total Gradient Descent runtime: {total_time:.4f} seconds")
print("Final Weight Matrix W:\n", W_hat)