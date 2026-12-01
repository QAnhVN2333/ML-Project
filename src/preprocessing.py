"""Preprocessing API templates shared by the project team."""

from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator


def load_and_sample_data(
    data_path: Path,
    n_samples: int = 15_000,
    random_state: int = 42,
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
    # TODO [Bạn A] [MIDTERM]: Đọc train.csv và lấy mẫu phân tầng theo satisfaction; giữ nguyên nhãn và chưa fit preprocessing.
    raise NotImplementedError("TODO: load and stratified-sample the source data")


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
    # TODO [Bạn A] [MIDTERM]: Bỏ Unnamed: 0/id; mã hóa đúng hai nhãn thành 1/0 và bảo toàn thứ tự hàng.
    raise NotImplementedError("TODO: separate features and encode the target")


def split_train_validation(
    X: pd.DataFrame,
    y: pd.Series,
    validation_size: float,
    random_state: int = 42,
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
    # TODO [Bạn A] [MIDTERM]: Dùng split phân tầng theo y; chia trước mọi thao tác fit để chống data leakage.
    raise NotImplementedError("TODO: create a stratified train-validation split")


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
    # TODO [Bạn A] [MIDTERM]: Phân loại cột số/category theo dtype và xác nhận không cột nào bị bỏ sót.
    raise NotImplementedError("TODO: identify numeric and categorical columns")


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
    # TODO [Bạn A] [MIDTERM]: Tạo transformer median-imputer + StandardScaler và categorical imputer + OneHotEncoder; tuyệt đối không fit tại đây.
    raise NotImplementedError("TODO: build, but do not fit, the preprocessor")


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
    # TODO [Bạn A] [MIDTERM]: Ghép preprocessor và estimator trong Pipeline để mọi bước fit chỉ thấy tập train.
    raise NotImplementedError("TODO: compose preprocessing and estimator")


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
    # TODO [Bạn A] [MIDTERM]: Đếm feature sau encoding từ transformer đã fit trên train, dùng làm đầu vào tính số chiều 1/3.
    raise NotImplementedError("TODO: count transformed feature columns")