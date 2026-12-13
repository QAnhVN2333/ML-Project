"""Shared data, experiment, and output contracts for the project."""

from pathlib import Path
from typing import Dict, Tuple

RANDOM_STATE = 42
N_SAMPLES = 15_000

# These are validation fractions for the requested train:validation ratios:
# 4:1, 7:3, and 6:4, respectively.
SPLIT_RATIOS: Tuple[float, ...] = (0.2, 0.3, 0.4)

DATA_PATH = Path("data/train.csv")
FIGURES_DIR = Path("reports/figures")
TABLES_DIR = Path("reports/tables")

TARGET_COLUMN = "satisfaction"
ID_COLUMNS: Tuple[str, ...] = ("Unnamed: 0", "id")
DESCRIPTIVE_NUMERIC_COLUMNS: Tuple[str, ...] = (
    "Age",
    "Flight Distance",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
)
TARGET_MAPPING: Dict[str, int] = {
    "neutral or dissatisfied": 0,
    "satisfied": 1,
}

# Keep the same columns and order in every experiment output. NaN is used for
# metrics that do not apply to a particular task.
RESULT_COLUMNS: Tuple[str, ...] = (
    "stage",
    "task",
    "model",
    "data_variant",
    "train_fraction",
    "validation_fraction",
    "accuracy",
    "f1",
    "roc_auc",
    "mae",
    "rmse",
    "r2",
    "silhouette",
    "ari",
    "fit_seconds",
    "random_state",
)
