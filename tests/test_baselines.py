import numpy as np
import pandas as pd
import pytest

from ml.data_loader import drop_forbidden_columns, verify_no_leakage
from ml.baselines.usual_result import (
    compute_log_ratio_target,
    evaluate_usual_result_baseline,
)
from ml.baselines.percentile_range import (
    fit_percentile_baseline,
    evaluate_percentile_baseline,
)
from ml.baselines.trend_baselines import (
    compute_topic_growth,
    top_k_precision_vs_top_20pct,
)
from ml.baselines.auditor_baseline import (
    score_sudden_jump_creator,
    flag_sudden_jump_creators,
)
from ml.eval.bootstrap_ci import bootstrap_clear_win


def test_drop_forbidden_columns():
    df = pd.DataFrame(
        {"creator_id": ["c1"], "follower_count": [1000], "result_metric": [50]}
    )
    cleaned = drop_forbidden_columns(df)
    assert "follower_count" not in cleaned.columns
    assert "result_metric" in cleaned.columns


def test_verify_no_leakage_catches_overlap():
    train = pd.DataFrame(
        {"creator_id": ["c1"], "published_at": [pd.Timestamp("2025-01-01")]}
    )
    tune = pd.DataFrame(
        {"creator_id": ["c1"], "published_at": [pd.Timestamp("2025-02-01")]}
    )
    with pytest.raises(AssertionError):
        verify_no_leakage(train, tune, unseen_creators={"c1"})


def test_log_ratio_and_usual_baseline():
    y = compute_log_ratio_target(np.array([9.0, 99.0]), np.array([9.0, 9.0]))
    assert np.isclose(y[0], 0.0)
    assert np.isclose(y[1], np.log(100.0 / 10.0))

    df = pd.DataFrame({"result_metric": [9.0, 99.0], "usual_result": [9.0, 9.0]})
    res = evaluate_usual_result_baseline(df)
    assert res["n_posts"] == 2
    assert np.isclose(res["mae"], np.log(10.0) / 2.0)


def test_percentile_range_baseline():
    train = pd.DataFrame(
        {"result_metric": np.linspace(10, 100, 100), "usual_result": np.full(100, 50.0)}
    )
    bounds = fit_percentile_baseline(train)
    assert bounds["q_high"] > bounds["q_low"]

    ev = evaluate_percentile_baseline(train, bounds)
    assert 0.78 <= ev["coverage"] <= 0.82
    assert np.isclose(ev["avg_width"], bounds["q_high"] - bounds["q_low"])


def test_trend_growth_edge_cases():
    growth = compute_topic_growth(np.array([0.0, 15.0]), np.array([0.0, 5.0]))
    assert np.isclose(growth[0], 1.0)
    assert np.isclose(growth[1], 2.0)

    frame = pd.DataFrame(
        {"actual_growth": [1.0, 1.2, 1.5, 2.0, 3.0]},
        index=["t1", "t2", "t3", "t4", "t5"],
    )
    prec = top_k_precision_vs_top_20pct(frame, ["t5", "t1"], k=2)
    assert np.isclose(prec, 0.5)


def test_sudden_jump_baseline():
    df = pd.DataFrame(
        {
            "creator_id": ["c1", "c1", "c1", "c2", "c2", "c2"],
            "published_at": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                ]
            ),
            "result_metric": [9.0, 49.0, 49.0, 9.0, 99.0, 9.0],
            "usual_result": [9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
        }
    )
    assert np.isclose(score_sudden_jump_creator(df[df["creator_id"] == "c1"]), 5.0)
    assert np.isclose(score_sudden_jump_creator(df[df["creator_id"] == "c2"]), 1.0)
    flagged = flag_sudden_jump_creators(df, top_k=1)
    assert flagged == ["c1"]


def test_bootstrap_clear_win():
    res = bootstrap_clear_win(np.array([0.5, 0.6, 0.4, 0.7, 0.55]))
    assert res["clear_win"] is True
    assert res["ci_low"] > 0.0
