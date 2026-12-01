"""Shared evaluation helpers and result-schema implementation."""

from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, TypeVar, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)

from .constants import RANDOM_STATE, RESULT_COLUMNS

MetricValue = Union[str, int, float]
ResultRecord = Dict[str, MetricValue]
_T = TypeVar("_T")


def measure_runtime(
    function: Callable[..., _T],
    *args: Any,
    **kwargs: Any,
) -> Tuple[_T, float]:
    """Run a callable once and return its result and elapsed wall time.

    Args:
        function: Callable to time, e.g. ``pipeline.fit``.
        *args: Positional arguments forwarded to the callable.
        **kwargs: Keyword arguments forwarded to the callable.

    Returns:
        ``(function_result, elapsed_seconds)``. Exceptions from the callable
        are allowed to propagate so failed runs are not reported as success.
    """
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, perf_counter() - start


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Calculate standard binary-classification metrics.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_pred: Predicted binary labels, shape ``(n_samples,)``.
        y_score: Optional continuous score for the positive class, such as
            ``predict_proba(X)[:, 1]`` or ``decision_function(X)``. ROC-AUC
            must use this score rather than hard class predictions.

    Returns:
        A dictionary with ``accuracy``, ``f1``, and ``roc_auc``. ROC-AUC is
        NaN when no continuous score is supplied.
    """
    scores = np.asarray(y_score).reshape(-1) if y_score is not None else None
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(y_true, scores))
            if scores is not None
            else float("nan")
        ),
    }


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Calculate standard regression metrics for converted 2.4(c) tasks.

    Args:
        y_true: Continuous target values, shape ``(n_samples,)``.
        y_pred: Continuous predictions, shape ``(n_samples,)``.

    Returns:
        A dictionary containing mean absolute error, root mean squared error,
        and coefficient of determination (R²).
    """
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    output_path: Path,
    title: str,
) -> Path:
    """Plot and save a labeled confusion matrix at 300 DPI.

    Args:
        y_true: Ground-truth class labels.
        y_pred: Predicted class labels aligned with y_true.
        class_names: Display labels in the same class order as the matrix.
        output_path: Image destination; parent directories are created.
        title: Descriptive figure title.

    Returns:
        The path of the saved figure.
    """
    matrix = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )
    figure, axis = plt.subplots()
    display.plot(ax=axis, colorbar=False)
    axis.set_title(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    output_path: Path,
    title: str,
) -> Path:
    """Plot and save a binary ROC curve at 300 DPI.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous positive-class scores from probability or
            decision-function output, shape ``(n_samples,)``.
        output_path: Image destination; parent directories are created.
        title: Descriptive figure title.

    Returns:
        The path of the saved figure.
    """
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_score)
    figure, axis = plt.subplots()
    axis.plot(false_positive_rate, true_positive_rate, label="ROC")
    axis.plot((0, 1), (0, 1), linestyle="--", label="Chance")
    axis.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=title,
    )
    axis.legend(loc="lower right")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def build_result_record(
    stage: str,
    task: str,
    model: str,
    data_variant: str,
    train_fraction: float,
    validation_fraction: float,
    metrics: Mapping[str, float],
    fit_seconds: float,
    random_state: int = RANDOM_STATE,
) -> ResultRecord:
    """Create one experiment row using the project's fixed result schema.

    Args:
        stage: Delivery milestone, e.g. ``"MIDTERM"`` or ``"FINAL"``.
        task: Task section, e.g. ``"classification"``, ``"regression"``,
            or ``"clustering"``.
        model: Model name.
        data_variant: Input representation, e.g. ``"original"`` or
            ``"reduced_1_3"``.
        train_fraction: Fraction of data assigned to training.
        validation_fraction: Fraction assigned to validation.
        metrics: Metric names and numeric values; recognized names are
            defined by RESULT_COLUMNS.
        fit_seconds: Measured training duration in seconds.
        random_state: Seed associated with this experiment.

    Returns:
        A mapping with every RESULT_COLUMNS field in the shared schema;
        metrics not applicable to this experiment are NaN.
    """
    metadata = {
        "stage": stage,
        "task": task,
        "model": model,
        "data_variant": data_variant,
        "train_fraction": float(train_fraction),
        "validation_fraction": float(validation_fraction),
        "fit_seconds": float(fit_seconds),
        "random_state": int(random_state),
    }
    metric_columns = set(RESULT_COLUMNS) - set(metadata)
    unexpected_metrics = set(metrics) - metric_columns
    if unexpected_metrics:
        raise ValueError(
            f"Unsupported result metrics: {sorted(unexpected_metrics)}"
        )
    record: ResultRecord = {
        column: float("nan") for column in RESULT_COLUMNS
    }
    record.update(metadata)
    record.update({name: float(value) for name, value in metrics.items()})
    return {column: record[column] for column in RESULT_COLUMNS}


def results_to_dataframe(
    records: Sequence[Mapping[str, MetricValue]],
) -> pd.DataFrame:
    """Convert experiment records to a DataFrame with fixed column order.

    Args:
        records: Result mappings created by ``build_result_record``.

    Returns:
        A DataFrame containing exactly RESULT_COLUMNS, including for an empty
        input sequence.
    """
    unexpected_columns = {
        key for record in records for key in record if key not in RESULT_COLUMNS
    }
    if unexpected_columns:
        raise ValueError(
            f"Unsupported result columns: {sorted(unexpected_columns)}"
        )
    return pd.DataFrame(records, columns=RESULT_COLUMNS)


def save_results_table(
    results: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Save a result table as CSV after validating the shared schema.

    Args:
        results: Results DataFrame with exactly the RESULT_COLUMNS schema.
        output_path: CSV destination; parent directories are created.

    Returns:
        The path of the written CSV file.
    """
    if tuple(results.columns) != RESULT_COLUMNS:
        raise ValueError(
            "Results columns must match the shared RESULT_COLUMNS schema "
            "and order."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return output_path
