"""Clustering API templates for unsupervised experiments."""

from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.sparse import spmatrix
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

Matrix = Union[np.ndarray, spmatrix]


def fit_kmeans(
    X: Matrix,
    n_clusters: int,
    random_state: int = 42,
) -> Tuple[KMeans, np.ndarray]:
    """Fit K-Means and return its cluster assignment for each row.

    Args:
        X: Numeric feature matrix of shape ``(n_samples, n_features)``.
            It must not include the satisfaction target.
        n_clusters: Number of clusters to fit.
        random_state: Seed for reproducible initialization.

    Returns:
        ``(fitted_model, cluster_labels)`` where labels has shape
        ``(n_samples,)``. Ground-truth labels are not accepted as input.
    """
    # TODO [Hoàng Gia Bảo] [FINAL]: Fit K-Means trên X không chứa satisfaction; khảo sát số cụm và giữ random_state cố định.
    raise NotImplementedError("TODO: fit K-Means on unlabeled features")


def fit_gmm(
    X: Matrix,
    n_components: int,
    random_state: int = 42,
) -> Tuple[GaussianMixture, np.ndarray]:
    """Fit a Gaussian Mixture Model and return its cluster assignments.

    Args:
        X: Numeric feature matrix of shape ``(n_samples, n_features)``.
            It must not include the satisfaction target.
        n_components: Number of mixture components/clusters.
        random_state: Seed for reproducible initialization.

    Returns:
        ``(fitted_model, cluster_labels)`` where labels has shape
        ``(n_samples,)``. Ground-truth labels are not accepted as input.
    """
    # TODO [Hoàng Gia Bảo] [FINAL]: Fit GMM trên X không chứa satisfaction; chuyển sang biểu diễn phù hợp nếu sparse.
    raise NotImplementedError("TODO: fit GMM on unlabeled features")


def evaluate_clustering(
    X: Matrix,
    cluster_labels: np.ndarray,
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluate cluster geometry and, optionally, agreement with true labels.

    Args:
        X: Feature matrix used for clustering, shape
            ``(n_samples, n_features)``; it contains no target column.
        cluster_labels: Predicted cluster ID per row, shape ``(n_samples,)``.
        y_true: Optional true class labels used only to calculate ARI. Never
            pass these labels to a clustering estimator.

    Returns:
        A dictionary containing ``silhouette`` and, when y_true is given,
        ``ari``. Silhouette is undefined for degenerate cluster assignments
        (one cluster or one cluster per sample); handle that case explicitly.
    """
    # TODO [Hoàng Gia Bảo] [FINAL]: Tính Silhouette trên X và ARI với y_true chỉ để đánh giá, không dùng nhãn khi fit phân cụm.
    raise NotImplementedError("TODO: calculate clustering evaluation metrics")