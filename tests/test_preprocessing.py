import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    build_preprocessor,
    build_supervised_pipeline,
    get_encoded_feature_count,
    get_feature_columns,
    load_and_sample_data,
    split_features_target,
    split_train_validation,
)


def make_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Unnamed: 0": range(12),
            "id": range(100, 112),
            "numeric": [float(value) if value != 0 else np.nan for value in range(12)],
            "category": ["a", "b"] * 6,
            "satisfaction": ["satisfied", "neutral or dissatisfied"] * 6,
        }
    )


class PreprocessingTests(unittest.TestCase):
    def test_load_and_sample_is_stratified_and_reproducible(self) -> None:
        data = make_data()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            data.to_csv(path, index=False)

            first = load_and_sample_data(path, n_samples=8, random_state=42)
            second = load_and_sample_data(path, n_samples=8, random_state=42)

        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 8)
        self.assertEqual(first["satisfaction"].value_counts().to_dict(), {
            "satisfied": 4,
            "neutral or dissatisfied": 4,
        })

    def test_split_features_target_drops_ids_maps_labels_and_preserves_index(self) -> None:
        data = make_data().set_index(pd.Index(range(20, 32)))

        X, y = split_features_target(data)

        self.assertEqual(list(X.columns), ["numeric", "category"])
        self.assertEqual(y.tolist(), [1, 0] * 6)
        self.assertTrue(X.index.equals(y.index))

    def test_split_and_preprocessor_handle_missing_and_unseen_categories(self) -> None:
        X, y = split_features_target(make_data())
        X_train, X_validation, y_train, y_validation = split_train_validation(
            X, y, validation_size=0.25, random_state=42
        )
        X_validation = X_validation.copy()
        X_validation.iloc[0, X_validation.columns.get_loc("category")] = "unseen"

        numeric, categorical = get_feature_columns(X_train)
        preprocessor = build_preprocessor(numeric, categorical)
        transformed_train = preprocessor.fit_transform(X_train)
        transformed_validation = preprocessor.transform(X_validation)

        self.assertEqual(transformed_train.shape[0], len(y_train))
        self.assertEqual(transformed_validation.shape[0], len(y_validation))
        self.assertEqual(
            transformed_train.shape[1],
            transformed_validation.shape[1],
        )
        self.assertEqual(
            get_encoded_feature_count(preprocessor),
            transformed_train.shape[1],
        )

    def test_pipeline_fits_preprocessing_on_training_rows(self) -> None:
        X, y = split_features_target(make_data())
        X_train, _, y_train, _ = split_train_validation(
            X, y, validation_size=0.25, random_state=42
        )
        numeric, categorical = get_feature_columns(X_train)
        pipeline = build_supervised_pipeline(
            build_preprocessor(numeric, categorical),
            DecisionTreeClassifier(random_state=42),
        )

        pipeline.fit(X_train, y_train)

        self.assertTrue(
            set(pipeline.named_steps["preprocessor"]
                .named_transformers_["categorical"]
                .named_steps["encoder"].categories_[0]).issubset({"a", "b"})
        )

    def test_unknown_target_label_fails_explicitly(self) -> None:
        data = make_data()
        data.loc[0, "satisfaction"] = "unknown"

        with self.assertRaisesRegex(ValueError, "Unexpected labels"):
            split_features_target(data)


if __name__ == "__main__":
    unittest.main()
