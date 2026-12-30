import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from ml.config import DATA_DIR, GLOBAL_SEED, REPORTS_DIR, set_global_seed
from ml.data_loader import load_splits, split_seen_unseen
from ml.baselines.usual_result import evaluate_usual_result_baseline
from ml.baselines.percentile_range import (
    fit_percentile_baseline,
    evaluate_percentile_baseline,
)
from ml.baselines.trend_baselines import evaluate_trend_baselines
from ml.baselines.auditor_baseline import evaluate_sudden_jump_draw


def generate_synthetic_splits(data_dir: Path, seed: int = GLOBAL_SEED) -> None:
    rng = np.random.default_rng(seed)
    data_dir.mkdir(parents=True, exist_ok=True)

    n_creators = 60
    unseen_ids = [f"creator_{i:03d}" for i in range(54, 60)]
    seen_ids = [f"creator_{i:03d}" for i in range(54)]
    topics = [f"topic_{i:02d}" for i in range(55)]

    train_rows = []
    tune_rows = []

    train_start = pd.Timestamp("2025-01-01")
    tune_start = pd.Timestamp("2025-07-01")

    for cid in seen_ids:
        usual = float(rng.uniform(500, 10000))
        for _ in range(40):
            ts = train_start + pd.Timedelta(days=int(rng.integers(0, 175)))
            result = max(0.0, usual * float(np.exp(rng.normal(0.0, 0.35))))
            train_rows.append(
                {
                    "creator_id": cid,
                    "published_at": ts,
                    "topic": rng.choice(topics),
                    "result_metric": result,
                    "usual_result": usual,
                    "caption": "Sample post caption",
                    "follower_count": int(rng.integers(5000, 500000)),
                }
            )
        for _ in range(25):
            ts = tune_start + pd.Timedelta(days=int(rng.integers(0, 120)))
            result = max(0.0, usual * float(np.exp(rng.normal(0.0, 0.35))))
            tune_rows.append(
                {
                    "creator_id": cid,
                    "published_at": ts,
                    "topic": rng.choice(topics),
                    "result_metric": result,
                    "usual_result": usual,
                    "caption": "Sample tune caption",
                    "follower_count": int(rng.integers(5000, 500000)),
                }
            )

    for cid in unseen_ids:
        usual = float(rng.uniform(500, 10000))
        for _ in range(25):
            ts = tune_start + pd.Timedelta(days=int(rng.integers(0, 120)))
            result = max(0.0, usual * float(np.exp(rng.normal(0.0, 0.4))))
            tune_rows.append(
                {
                    "creator_id": cid,
                    "published_at": ts,
                    "topic": rng.choice(topics),
                    "result_metric": result,
                    "usual_result": usual,
                    "caption": "Sample unseen caption",
                    "follower_count": int(rng.integers(5000, 500000)),
                }
            )

    pd.DataFrame(train_rows).to_parquet(data_dir / "train.parquet", index=False)
    pd.DataFrame(tune_rows).to_parquet(data_dir / "tune.parquet", index=False)
    pd.DataFrame({"creator_id": unseen_ids}).to_parquet(
        data_dir / "unseen_creators.parquet", index=False
    )


def run_all_baselines(data_dir: Path, output_path: Path) -> dict:
    set_global_seed(GLOBAL_SEED)
    train_df, tune_df, unseen_creators = load_splits(data_dir)
    splits = split_seen_unseen(tune_df, unseen_creators)

    usual_all = evaluate_usual_result_baseline(tune_df)
    usual_seen = evaluate_usual_result_baseline(splits["seen"])
    usual_unseen = evaluate_usual_result_baseline(splits["unseen"])

    bounds = fit_percentile_baseline(train_df)
    pct_eval = evaluate_percentile_baseline(tune_df, bounds)

    full_df = pd.concat([train_df, tune_df], ignore_index=True)
    min_tune = pd.to_datetime(tune_df["published_at"]).min()
    forecast_dates = [min_tune + pd.Timedelta(weeks=w) for w in range(5)]
    trend_eval = evaluate_trend_baselines(full_df, forecast_dates)

    sample_creators = sorted(tune_df["creator_id"].unique())[:50]
    auditor_df = tune_df[tune_df["creator_id"].isin(sample_creators)].copy()
    altered = set(sample_creators[:10])
    spike_creators = set(sample_creators[:3])
    mask = auditor_df["creator_id"].isin(spike_creators)
    auditor_df.loc[mask, "result_metric"] *= 5.0
    auditor_eval = evaluate_sudden_jump_draw(auditor_df, altered_creators=altered)

    report = {
        "seed": GLOBAL_SEED,
        "data_dir": str(data_dir),
        "follower_count_excluded": True,
        "baselines": {
            "influencer_intel_usual_result": {
                "overall": usual_all,
                "seen": usual_seen,
                "unseen": usual_unseen,
            },
            "influencer_intel_10th_90th_range": pct_eval,
            "trend_scout": trend_eval,
            "campaign_auditor_sudden_jump_smoke": auditor_eval,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Day 1 official baselines.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--output", type=Path, default=REPORTS_DIR / "day1_baselines.json"
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic Parquet splits before running baselines.",
    )
    args = parser.parse_args()

    if args.synthetic:
        generate_synthetic_splits(args.data_dir)

    report = run_all_baselines(args.data_dir, args.output)
    print(json.dumps(report, indent=2))
    print(f"\nSaved baseline summary to {args.output}")


if __name__ == "__main__":
    main()
