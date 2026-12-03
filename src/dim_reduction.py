"""Dimensionality-reduction API templates for PCA and TruncatedSVD."""

from typing import Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.sparse import issparse, spmatrix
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
    if n_features < 1:
        raise ValueError("n_features must be a positive integer (>= 1).")
    return max(1, n_features // 3)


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
    name = method.strip().lower()
    if name == "pca":
        return PCA(n_components=n_components, random_state=random_state)
    if name == "truncated_svd":
        return TruncatedSVD(n_components=n_components, random_state=random_state)
    raise ValueError(f"Unsupported method: {method!r}. Expected 'pca' or 'truncated_svd'.")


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
    rows = []
    X_dense = X_train.toarray() if issparse(X_train) else np.asarray(X_train)

    for method in methods:
        name = method.strip().lower()
        X_fit = X_dense if name == "pca" else X_train

        for n_comp in component_counts:
            reducer = build_reducer(
                method=method,
                n_components=n_comp,
                random_state=random_state,
            )
            reducer.fit(X_fit)
            evr = np.asarray(reducer.explained_variance_ratio_, dtype=float)
            cum_evr = np.cumsum(evr)

            rows.append(
                {
                    "method": name,
                    "n_components": n_comp,
                    "requires_dense": name == "pca" and issparse(X_train),
                    "explained_variance_ratio": evr.tolist(),
                    "cumulative_explained_variance": float(cum_evr[-1]),
                }
            )

    return pd.DataFrame(rows)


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
    name = method.strip().lower()
    if name == "pca":
        X_tr = X_train.toarray() if issparse(X_train) else np.asarray(X_train)
        X_val = X_validation.toarray() if issparse(X_validation) else np.asarray(X_validation)
    else:
        X_tr = X_train
        X_val = X_validation

    reducer = build_reducer(
        method=method,
        n_components=n_components,
        random_state=random_state,
    )
    X_train_reduced = np.asarray(reducer.fit_transform(X_tr))
    X_validation_reduced = np.asarray(reducer.transform(X_val))

    return reducer, X_train_reduced, X_validation_reduced