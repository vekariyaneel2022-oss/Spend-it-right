from pathlib import Path
from typing import Dict, Set, Tuple
import pandas as pd
from ml.config import FORBIDDEN_COLUMNS


def drop_forbidden_columns(df: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in df.columns if c.lower() in FORBIDDEN_COLUMNS]
    if present:
        df = df.drop(columns=present)
    remaining = [c for c in df.columns if c.lower() in FORBIDDEN_COLUMNS]
    assert not remaining, f"Forbidden follower columns still present: {remaining}"
    return df


def verify_no_leakage(
    train_df: pd.DataFrame,
    tune_df: pd.DataFrame,
    unseen_creators: Set[str],
    time_col: str = "published_at",
    creator_col: str = "creator_id",
) -> None:
    train_creators = set(train_df[creator_col].unique())
    overlap_unseen = train_creators.intersection(unseen_creators)
    assert not overlap_unseen, f"Unseen creator leakage in train split: {len(overlap_unseen)} creators"

    if time_col in train_df.columns and time_col in tune_df.columns:
        max_train_time = pd.to_datetime(train_df[time_col]).max()
        min_tune_time = pd.to_datetime(tune_df[time_col]).min()
        assert max_train_time < min_tune_time, (
            f"Temporal leakage detected: train max ({max_train_time}) >= tune min ({min_tune_time})"
        )


def load_splits(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Set[str]]:
    data_dir = Path(data_dir)
    train_path = data_dir / "train.parquet"
    tune_path = data_dir / "tune.parquet"
    unseen_path = data_dir / "unseen_creators.parquet"

    if not train_path.exists() or not tune_path.exists():
        raise FileNotFoundError(
            f"Missing Parquet splits in {data_dir}. Expected train.parquet and tune.parquet."
        )

    train_df = drop_forbidden_columns(pd.read_parquet(train_path))
    tune_df = drop_forbidden_columns(pd.read_parquet(tune_path))

    if unseen_path.exists():
        unseen_df = pd.read_parquet(unseen_path)
        unseen_creators = set(unseen_df["creator_id"].astype(str).unique())
    else:
        unseen_creators = set(tune_df["creator_id"].astype(str).unique()) - set(
            train_df["creator_id"].astype(str).unique()
        )

    train_df["creator_id"] = train_df["creator_id"].astype(str)
    tune_df["creator_id"] = tune_df["creator_id"].astype(str)

    verify_no_leakage(train_df, tune_df, unseen_creators)
    return train_df, tune_df, unseen_creators


def split_seen_unseen(
    tune_df: pd.DataFrame, unseen_creators: Set[str]
) -> Dict[str, pd.DataFrame]:
    is_unseen = tune_df["creator_id"].isin(unseen_creators)
    return {
        "seen": tune_df[~is_unseen].copy(),
        "unseen": tune_df[is_unseen].copy(),
    }
