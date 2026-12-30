from typing import List
import numpy as np
import pandas as pd
from ml.config import GLOBAL_SEED


def compute_topic_growth(next_4w: np.ndarray, last_4w: np.ndarray) -> np.ndarray:
    return (np.asarray(next_4w, dtype=np.float64) + 5.0) / (
        np.asarray(last_4w, dtype=np.float64) + 5.0
    )


def build_topic_forecast_frame(
    posts_df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    topic_col: str = "topic",
    time_col: str = "published_at",
    min_prior_8w_posts: int = 10,
) -> pd.DataFrame:
    ts = pd.to_datetime(posts_df[time_col])
    df = posts_df.assign(_ts=ts)

    w_prev_8_to_4 = df[(df["_ts"] >= cutoff_date - pd.Timedelta(weeks=8)) & (df["_ts"] < cutoff_date - pd.Timedelta(weeks=4))]
    w_last_4 = df[(df["_ts"] >= cutoff_date - pd.Timedelta(weeks=4)) & (df["_ts"] < cutoff_date)]
    w_next_4 = df[(df["_ts"] >= cutoff_date) & (df["_ts"] < cutoff_date + pd.Timedelta(weeks=4))]

    c_prev = w_prev_8_to_4.groupby(topic_col).size().rename("prev_4w")
    c_last = w_last_4.groupby(topic_col).size().rename("last_4w")
    c_next = w_next_4.groupby(topic_col).size().rename("next_4w")

    frame = pd.concat([c_prev, c_last, c_next], axis=1).fillna(0.0)
    frame["prior_8w"] = frame["prev_4w"] + frame["last_4w"]
    frame = frame[frame["prior_8w"] >= min_prior_8w_posts].copy()

    frame["momentum"] = compute_topic_growth(frame["last_4w"].values, frame["prev_4w"].values)
    frame["actual_growth"] = compute_topic_growth(frame["next_4w"].values, frame["last_4w"].values)
    return frame


def top_k_precision_vs_top_20pct(frame: pd.DataFrame, predicted_topics: List[str], k: int = 10) -> float:
    if len(frame) == 0:
        return 0.0
    n_top20 = max(1, int(np.ceil(0.20 * len(frame))))
    true_rising = set(frame.nlargest(n_top20, "actual_growth").index)
    hits = sum(1 for t in predicted_topics[:k] if t in true_rising)
    return float(hits / k)


def evaluate_trend_baselines(
    posts_df: pd.DataFrame,
    forecast_dates: List[pd.Timestamp],
    k: int = 10,
    seed: int = GLOBAL_SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    momentum_scores = []
    random_scores = []
    eligible_counts = []

    for dt in forecast_dates:
        frame = build_topic_forecast_frame(posts_df, pd.Timestamp(dt))
        if len(frame) < k:
            continue
        eligible_counts.append(len(frame))

        mom_preds = list(frame.nlargest(k, "momentum").index)
        momentum_scores.append(top_k_precision_vs_top_20pct(frame, mom_preds, k=k))

        rand_preds = list(rng.choice(frame.index.to_numpy(), size=k, replace=False))
        random_scores.append(top_k_precision_vs_top_20pct(frame, rand_preds, k=k))

    return {
        "n_dates": len(momentum_scores),
        "avg_eligible_topics": float(np.mean(eligible_counts)) if eligible_counts else 0.0,
        "momentum_top10_precision": float(np.mean(momentum_scores)) if momentum_scores else 0.0,
        "random_top10_precision": float(np.mean(random_scores)) if random_scores else 0.0,
        "theoretical_random_benchmark": 0.20,
    }
