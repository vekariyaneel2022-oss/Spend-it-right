import numpy as np
from ml.config import GLOBAL_SEED


def bootstrap_clear_win(
    creator_diffs: np.ndarray,
    n_boot: int = 1000,
    seed: int = GLOBAL_SEED,
) -> dict:
    diffs = np.asarray(creator_diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = [
        rng.choice(diffs, size=len(diffs), replace=True).mean()
        for _ in range(n_boot)
    ]
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean_gain": float(np.mean(means)),
        "ci_low": float(low),
        "ci_high": float(high),
        "clear_win": bool(low > 0),
    }
