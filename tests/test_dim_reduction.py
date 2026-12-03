import unittest

import numpy as np
from scipy.sparse import csr_matrix

from src.dim_reduction import (
    compare_explained_variance,
    fit_reduce_train_validation,
)


class DimReductionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = csr_matrix(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
            ]
        )

    def test_pca_transforms_sparse_train_and_validation(self) -> None:
        reducer, X_train_reduced, X_validation_reduced = (
            fit_reduce_train_validation(
                self.X[:4],
                self.X[4:],
                method="pca",
                n_components=2,
            )
        )

        self.assertEqual(reducer.mean_.shape, (3,))
        self.assertEqual(X_train_reduced.shape, (4, 2))
        self.assertEqual(X_validation_reduced.shape, (1, 2))
        np.testing.assert_allclose(reducer.mean_, self.X[:4].toarray().mean(axis=0))

    def test_explained_variance_comparison_accepts_sparse_input(self) -> None:
        results = compare_explained_variance(
            self.X,
            methods=["pca", "truncated_svd"],
            component_counts=[2],
        )

        self.assertEqual(results["method"].tolist(), ["pca", "truncated_svd"])
        self.assertTrue(np.isfinite(results["cumulative_explained_variance"]).all())


if __name__ == "__main__":
    unittest.main()
