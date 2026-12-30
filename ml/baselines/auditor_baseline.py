from typing import List, Set
import numpy as np
import pandas as pd


def score_sudden_jump_creator(
    creator_df: pd.DataFrame,
    result_col: str = "result_metric",
    usual_col: str = "usual_result",
    time_col: str = "published_at",
) -> float:
    ordered = creator_df.sort_values(time_col)
    ratios = (ordered[result_col].astype(float) + 1.0) / (
        ordered[usual_col].astype(float) + 1.0
    )
    if len(ratios) < 2:
        return 0.0
    min_two = ratios.rolling(2).min().dropna()
    return float(min_two.max()) if len(min_two) else 0.0


def flag_sudden_jump_creators(
    posts_df: pd.DataFrame,
    top_k: int = 10,
    creator_col: str = "creator_id",
) -> List[str]:
    scores = {}
    for cid, grp in posts_df.groupby(creator_col):
        scores[str(cid)] = score_sudden_jump_creator(grp)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [cid for cid, _ in ranked[:top_k]]


def evaluate_sudden_jump_draw(
    posts_df: pd.DataFrame,
    altered_creators: Set[str],
    top_k: int = 10,
) -> dict:
    flagged = set(flag_sudden_jump_creators(posts_df, top_k=top_k))
    caught = len(flagged.intersection(altered_creators))
    return {
        "caught": caught,
        "total_altered": len(altered_creators),
        "recall": float(caught / max(len(altered_creators), 1)),
    }
