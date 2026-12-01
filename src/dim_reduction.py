"""Dimensionality-reduction API templates for PCA and TruncatedSVD."""

from typing import Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.decomposition import PCA, TruncatedSVD

Matrix = Union[np.ndarray, spmatrix]
Reducer = Union[PCA, TruncatedSVD]


def compute_one_third_components(n_features: int) -> int:
    """Compute the target reduced dimension as one third of encoded features.

    Args:
        n_features: Positive number of columns after preprocessing/encoding.

    Returns:
        ``max(1, n_features // 3)``. Integer floor is used when the feature
        count is not divisible by three.
    """
    # TODO [Bạn B] [MIDTERM]: Chuyển số feature sau mã hóa thành số thành phần floor(n_features / 3), tối thiểu 1.
    raise NotImplementedError("TODO: calculate the one-third target dimension")


def build_reducer(
    method: str,
    n_components: int,
    random_state: int = 42,
) -> Reducer:
    """Create an unfitted PCA or TruncatedSVD reducer.

    Args:
        method: Case-insensitive reducer name, either ``"pca"`` or
            ``"truncated_svd"``.
        n_components: Number of output dimensions.
        random_state: Seed for stochastic reducer implementations.

    Returns:
        An unfitted PCA or TruncatedSVD estimator. Fit it on training data
        only before transforming validation or test data.
    """
    # TODO [Bạn B] [MIDTERM]: Khởi tạo PCA hoặc TruncatedSVD theo method; không fit tại hàm này.
    raise NotImplementedError("TODO: create a dimensionality reducer")


def compare_explained_variance(
    X_train: Matrix,
    methods: Sequence[str],
    component_counts: Sequence[int],
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare explained variance for reducers fitted on training features.

    Args:
        X_train: Encoded training matrix of shape ``(n_samples, n_features)``.
        methods: Reducer names to compare, normally PCA and TruncatedSVD.
        component_counts: Component counts to inspect, normally 4–6 values.
        random_state: Seed forwarded to each reducer.

    Returns:
        A DataFrame with one row per method/component count and consistent
        columns for component count, per-component explained variance, and
        cumulative explained variance.
    """
    # TODO [Bạn B] [MIDTERM]: Fit từng reducer trên X_train, thu explained_variance_ratio_; ghi rõ PCA cần dense nếu đầu vào sparse.
    raise NotImplementedError("TODO: compare explained variance on training data")


def fit_reduce_train_validation(
    X_train: Matrix,
    X_validation: Matrix,
    method: str,
    n_components: int,
    random_state: int = 42,
) -> Tuple[Reducer, np.ndarray, np.ndarray]:
    """Fit a reducer on train data and transform train and validation data.

    Args:
        X_train: Encoded training matrix with shape
            ``(n_train, n_features)``.
        X_validation: Encoded validation matrix with the same feature
            columns and shape ``(n_validation, n_features)``.
        method: ``"pca"`` or ``"truncated_svd"``.
        n_components: Requested reduced dimension, e.g. one third of the
            encoded feature count.
        random_state: Seed forwarded to the reducer.

    Returns:
        ``(fitted_reducer, X_train_reduced, X_validation_reduced)``; both
        transformed arrays have ``n_components`` columns. Only X_train is
        passed to fit.
    """
    # TODO [Bạn B] [MIDTERM]: Fit reducer duy nhất trên X_train, transform riêng train/validation; không fit lại trên validation.
    raise NotImplementedError("TODO: fit reducer on train and transform both splits")