"""Leakage-safe preprocessing helpers shared by the project team."""

from numbers import Integral
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .constants import ID_COLUMNS, N_SAMPLES, RANDOM_STATE, TARGET_COLUMN, TARGET_MAPPING


def load_and_sample_data(
    data_path: Path,
    n_samples: int = N_SAMPLES,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Load the project CSV and return a reproducible stratified sample.

    Args:
        data_path: Path to ``data/train.csv``; the CSV must contain the
            ``satisfaction`` target column.
        n_samples: Number of rows to sample, normally 15,000.
        random_state: Seed used for reproducible stratified sampling.

    Returns:
        A DataFrame with ``n_samples`` sampled rows, including the original
        target column. No imputer, encoder, scaler, or reducer is fitted here.
    """
    data = pd.read_csv(data_path)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain the target column {TARGET_COLUMN!r}.")
    if not isinstance(n_samples, Integral) or isinstance(n_samples, bool) or n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")
    if n_samples > len(data):
        raise ValueError(
            f"Cannot sample {n_samples} rows from a dataset with {len(data)} rows."
        )
    if data[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column {TARGET_COLUMN!r} contains missing values.")
    if data[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Stratified sampling requires at least two target classes.")
    if data[TARGET_COLUMN].value_counts().min() < 2:
        raise ValueError("Each target class must contain at least two rows to stratify.")

    sampled_data, _ = train_test_split(
        data,
        train_size=int(n_samples),
        random_state=random_state,
        stratify=data[TARGET_COLUMN],
    )
    return sampled_data


def split_features_target(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate features from the binary satisfaction target.

    Args:
        data: Raw sampled data with one row per passenger and a
            ``satisfaction`` column.

    Returns:
        ``(X, y)`` where X is a DataFrame without identifier or target
        columns, and y is a Series encoded as 1 for satisfied and 0 for
        neutral or dissatisfied.
    """
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain the target column {TARGET_COLUMN!r}.")
    if data.empty:
        raise ValueError("Cannot split features and target from an empty dataset.")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column {TARGET_COLUMN!r} contains missing values.")

    unknown_labels = set(data[TARGET_COLUMN].unique()) - set(TARGET_MAPPING)
    if unknown_labels:
        raise ValueError(
            f"Unexpected labels in {TARGET_COLUMN!r}: {sorted(unknown_labels, key=str)}"
        )

    y = data[TARGET_COLUMN].map(TARGET_MAPPING).astype("int64")
    X = data.drop(columns=[TARGET_COLUMN, *ID_COLUMNS], errors="ignore")
    if X.shape[1] == 0:
        raise ValueError("No feature columns remain after removing target and identifiers.")
    return X, y


def split_train_validation(
    X: pd.DataFrame,
    y: pd.Series,
    validation_size: float,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split rows into train and validation partitions with stratification.

    Args:
        X: Raw feature DataFrame with shape ``(n_samples, n_features)``.
        y: Binary target Series aligned row-for-row with X.
        validation_size: Fraction assigned to validation; use 0.2, 0.3, or
            0.4 for train:validation ratios 4:1, 7:3, or 6:4.
        random_state: Seed for reproducible splitting.

    Returns:
        ``(X_train, X_validation, y_train, y_validation)``. All returned
        objects preserve the source feature columns and aligned indices.
    """
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be greater than 0 and less than 1.")
    if X.empty:
        raise ValueError("Cannot split an empty feature DataFrame.")
    if len(X) != len(y) or not X.index.equals(y.index):
        raise ValueError("X and y must have the same rows in the same index order.")
    if y.isna().any():
        raise ValueError("Target values must not be missing before splitting.")

    X_train, X_validation, y_train, y_validation = train_test_split(
        X,
        y,
        test_size=validation_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_validation, y_train, y_validation


def get_feature_columns(
    X: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """Identify numeric and categorical input columns.

    Args:
        X: Raw feature DataFrame, excluding target and identifier columns.

    Returns:
        ``(numeric_features, categorical_features)`` as column-name lists.
        The two lists must be disjoint and together cover every column in X.
    """
    if X.empty or X.shape[1] == 0:
        raise ValueError("X must contain at least one row and one feature column.")

    numeric_features = list(X.select_dtypes(include=["number"]).columns)
    numeric_set = set(numeric_features)
    categorical_features = [column for column in X.columns if column not in numeric_set]
    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric and categorical data.

    Args:
        numeric_features: Names of numeric columns; impute missing values
            with the median and scale numeric values.
        categorical_features: Names of categorical columns; impute missing
            values and one-hot encode with unknown categories ignored.

    Returns:
        An **unfitted** sklearn ColumnTransformer. It must only be fitted on
        X_train, preferably as part of a Pipeline.
    """
    if not numeric_features and not categorical_features:
        raise ValueError("At least one numeric or categorical feature is required.")
    if len(set(numeric_features)) != len(numeric_features):
        raise ValueError("numeric_features must not contain duplicate columns.")
    if len(set(categorical_features)) != len(categorical_features):
        raise ValueError("categorical_features must not contain duplicate columns.")
    overlap = set(numeric_features) & set(categorical_features)
    if overlap:
        raise ValueError(
            f"Features cannot be both numeric and categorical: {sorted(overlap)}"
        )

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_supervised_pipeline(
    preprocessor: ColumnTransformer,
    estimator: BaseEstimator,
) -> Pipeline:
    """Compose preprocessing and an estimator into a leakage-safe pipeline.

    Args:
        preprocessor: Unfitted ColumnTransformer created for the input
            feature columns.
        estimator: Unfitted sklearn classifier or regressor.

    Returns:
        An unfitted sklearn Pipeline. Calling fit on training rows fits both
        preprocessing and the estimator using training data only.
    """
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("estimator", estimator),
        ]
    )


def get_encoded_feature_count(
    fitted_preprocessor: ColumnTransformer,
) -> int:
    """Return the number of transformed features from a fitted preprocessor.

    Args:
        fitted_preprocessor: ColumnTransformer already fitted on training
            data; it must expose ``get_feature_names_out``.

    Returns:
        The integer number of columns after imputation, scaling, and
        one-hot encoding.
    """
    return len(fitted_preprocessor.get_feature_names_out())