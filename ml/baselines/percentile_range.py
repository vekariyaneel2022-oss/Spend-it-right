import numpy as np
import pandas as pd
from ml.baselines.usual_result import compute_log_ratio_target


def fit_percentile_baseline(
    train_df: pd.DataFrame,
    result_col: str = "result_metric",
    usual_col: str = "usual_result",
    low_q: float = 10.0,
    high_q: float = 90.0,
) -> dict:
    y_train = compute_log_ratio_target(
        train_df[result_col].values, train_df[usual_col].values
    )
    q_low, q_high = np.percentile(y_train, [low_q, high_q])
    return {"q_low": float(q_low), "q_high": float(q_high)}


def evaluate_percentile_baseline(
    tune_df: pd.DataFrame,
    bounds: dict,
    result_col: str = "result_metric",
    usual_col: str = "usual_result",
) -> dict:
    y_true = compute_log_ratio_target(
        tune_df[result_col].values, tune_df[usual_col].values
    )
    q_low, q_high = bounds["q_low"], bounds["q_high"]
    covered = (y_true >= q_low) & (y_true <= q_high)
    return {
        "q_low": q_low,
        "q_high": q_high,
        "coverage": float(np.mean(covered)),
        "avg_width": float(q_high - q_low),
        "n_posts": int(len(y_true)),
    }
