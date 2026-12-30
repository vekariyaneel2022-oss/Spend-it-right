import numpy as np
import pandas as pd


def compute_log_ratio_target(result: np.ndarray, usual: np.ndarray) -> np.ndarray:
    result_arr = np.asarray(result, dtype=np.float64)
    usual_arr = np.asarray(usual, dtype=np.float64)
    if np.any(result_arr < 0) or np.any(usual_arr < 0):
        raise ValueError("result and usual values must be non-negative.")
    return np.log((result_arr + 1.0) / (usual_arr + 1.0))


def evaluate_usual_result_baseline(
    df: pd.DataFrame,
    result_col: str = "result_metric",
    usual_col: str = "usual_result",
) -> dict:
    y_true = compute_log_ratio_target(df[result_col].values, df[usual_col].values)
    y_pred = np.zeros_like(y_true)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {
        "mae": mae,
        "n_posts": int(len(y_true)),
    }
