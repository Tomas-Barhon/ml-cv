import argparse
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import seaborn
from matplotlib.colors import LogNorm
from sklearn.metrics import confusion_matrix

parser = argparse.ArgumentParser()
parser.add_argument(
    "--threshold", default=0.35, type=float, help="Custom classification threshold."
)
parser.add_argument("--classifier", default=0, type=int, help="Classifier index.")


def main(args: argparse.Namespace):
    # Example of data with binary classification.
    # - Columns 0 - 4 are the output of five different classifiers (probability of
    #   belonging to the class 1).
    # - Column 5 is the true class.
    roc_data = scipy.io.loadmat("RocInput5.mat")
    roc_data = roc_data["RocInput5"]

    # TODO: Choose the classification threshold 'threshold' from [0, 1] (modify
    # the argument).
    threshold = args.threshold

    # TODO: Choose the examined classifier (modify the argument).
    classifier_idx = args.classifier
    roc_data_labels = roc_data[:, 5]
    classifier_predictions = roc_data[:, classifier_idx] >= threshold
    # TODO: Inspect the matrix. Are the data balanced?
    # We want to order the items in the matrix as [positive, negative] hence the argument
    # label=[1, 0].
    cm = confusion_matrix(roc_data_labels, classifier_predictions, labels=[1, 0])
    print(f"Confusion matrix as a numpy array for threshold {threshold}.")
    print(cm)

    # TODO: Change the following list of thresholds to the ones you want to investigate,
    # e.g., linearly spaced values over [0, 1] interval.
    thresholds = [threshold]
    visualize_at_thresholds(roc_data, roc_data_labels, thresholds, classifier_idx)


def visualize_at_thresholds(
    roc_data: np.ndarray,
    roc_data_labels: np.ndarray,
    thresholds: Sequence[float],
    classifier_idx: int,
) -> None:
    predictions = [roc_data[:, classifier_idx] >= t for t in thresholds]
    fig, ax = plt.subplots(1, len(predictions), figsize=(len(predictions) * 4, 3.5))
    for i in range(len(predictions)):
        ax_i: plt.Axes = ax[i] if len(predictions) > 1 else ax
        cm_i = confusion_matrix(roc_data_labels, predictions[i], labels=[1, 0]).astype(
            int
        )
        labels = ["positive", "negative"]
        seaborn.heatmap(
            cm_i,
            cmap="Blues",
            square=True,
            annot=True,
            fmt="d",
            norm=LogNorm(),
            xticklabels=labels,
            yticklabels=labels,
            ax=ax_i,
        )
        ax_i.set_xlabel("Predicted")
        ax_i.set_ylabel("True")
        ax_i.set_title(f"Threshold: {thresholds[i]}")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
