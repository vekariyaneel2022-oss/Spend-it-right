import os
import random
from pathlib import Path
import numpy as np

GLOBAL_SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "splits"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
REPORTS_DIR = ROOT_DIR / "ml" / "reports"

FORBIDDEN_COLUMNS = {
    "followers",
    "follower_count",
    "followers_count",
    "subscriber_count",
    "subscribers",
}

def set_global_seed(seed: int = GLOBAL_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
