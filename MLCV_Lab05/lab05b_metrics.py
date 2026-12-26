import argparse
from typing import Tuple

import numpy as np
import scipy.io
from lab05_help import visualize_metric_arrays
from sklearn.metrics import confusion_matrix

parser = argparse.ArgumentParser()
parser.add_argument(
    "--threshold", default=0.75, type=float, help="Custom classification threshold."
)


def classifier_metrics(
    confusion_matrix: np.ndarray,
) -> Tuple[float, float, float, float, float]:
    # TODO: Compute classifier metrics listed below.
    # - ACC - accuracy / percentage of correctly classified examples
    # - ERR - error rate
    # - TPR - sensitivity / recall / true positive rate
    # - FPR - false positive rate
    # - PPV - precision / positive predicted value
    acc = np.mean(np.diag(confusion_matrix) / np.sum(confusion_matrix, axis=1))
    err = 1 - acc
    tpr = confusion_matrix[0, 0] / np.sum(confusion_matrix[0, :])
    fpr = confusion_matrix[1, 0] / np.sum(confusion_matrix[1, :])
    # NOTE: What if there are no positive predictions?
    ppv = (
        confusion_matrix[0, 0] / np.sum(confusion_matrix[:, 0])
        if np.sum(confusion_matrix[:, 0]) > 0
        else 0.0
    )

    return acc, err, tpr, fpr, ppv


def main(args: argparse.Namespace):
    # Example of data with binary classification.
    # - Columns 0 - 4 are the output of five different classifiers (probability of
    #   belonging to the class 1).
    # - Column 5 is the true class.
    roc_data = scipy.io.loadmat("RocInput5.mat")
    roc_data = roc_data["RocInput5"]

    classifier_idx = 0
    roc_data_labels = roc_data[:, 5]
    classifier_predictions = roc_data[:, classifier_idx] >= args.threshold
    # TODO: Implement the function 'classifier_metrics' so that it returns the correct
    # values.
    # - Use 'confusion_matrix' as in lab05a to get the matrix necessary for our function.
    # TODO: Compare the metric values for all 5 classifiers for the same threshold.
    threshold = args.threshold
    for i in range(5):
        cm = confusion_matrix(roc_data_labels, classifier_predictions, labels=[1, 0])
        acc, err, tpr, fpr, ppv = classifier_metrics(cm)
        print(
            (
                f"Classifier {i}: ACC: {acc:.5f}, ERR: {err:.5f}, "
                f"TPR: {tpr:.5f}, FPR: {fpr:.5f}, PPV: {ppv:.5f}"
            )
        )

    # Computation of metric values for all classifiers and all thresholds.
    thresholds = np.linspace(0, 1, 20)
    c_accs, c_errs, c_tprs, c_fprs, c_ppvs = roc_metric_arrays(roc_data, thresholds)

    # Visualisation of the metric arrays as graphs.
    names = [
        "Accuracy",
        "Error rate",
        "True positive rate",
        "False positive rate",
        "Positive predictive value",
    ]
    sets = [c_accs, c_errs, c_tprs, c_fprs, c_ppvs]
    visualize_metric_arrays(sets, names, thresholds)


def roc_metric_arrays(
    roc_data: np.ndarray, thresholds: np.ndarray
) -> Tuple[np.ndarray, ...]:
    # Metrics in order: ACC, ERR, TPR, FPR, PPV
    num_metrics = 5
    # Metric arrays belonging to all classes
    metrics_ar = [[] for i in range(num_metrics)]
    for i in range(5):
        # Metric arrays belonging to a single classifier
        clf_metrics_ar = [[] for i in range(num_metrics)]
        for threshold in thresholds:
            cm = confusion_matrix(
                roc_data[:, 5], roc_data[:, i] >= threshold, labels=[1, 0]
            )
            metrics = classifier_metrics(cm)
            for m_i, m in enumerate(metrics):
                clf_metrics_ar[m_i].append(m)
        for m_clf_i, m_clf in enumerate(clf_metrics_ar):
            metrics_ar[m_clf_i].append(m_clf)
    return metrics_ar


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
