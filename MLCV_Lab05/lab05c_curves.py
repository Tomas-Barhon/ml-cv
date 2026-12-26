import argparse
from typing import List, Sequence, Tuple

import lab05_help
import lab05b_metrics
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

parser = argparse.ArgumentParser()
# TODO: Use 'test' argument to run the individual tests. First, complete 'pr', 'roc', 'f1'
# and then 'ap'.
parser.add_argument(
    "--task",
    default="pr",
    type=str,
    choices=["pr", "roc", "f1", "ap"],
    help="Investigated curve, one of: 'pr', 'roc', 'f1', 'ap'.",
)
parser.add_argument(
    "--seed", default=1337, type=int, help="Seed for the random classifier."
)
parser.add_argument(
    "--num_thresholds",
    default=11,
    type=int,
    help="Number of thresholds for linearly-spaced curve plotting.",
)
parser.add_argument(
    "--ap_clf",
    default=1,
    type=int,
    help="Index of the classifier shown in the 'ap' test.",
)


def linear_thresholds(num_thresholds: int) -> np.ndarray:
    # TODO: Compute linearly spaced thresholds for a classifier.
    # - Use 'num_thresholds' as the number of linearly-spaced thresholds.
    thresholds = np.linspace(0, 1, num_thresholds)
    return thresholds


def exact_thresholds(classifier_data: np.ndarray) -> np.ndarray:
    # TODO: Compute exact threshold values for a classifier.
    # - Exact thresholds means that you should return all values where the classifier
    #   probabilities change in the ascending order.
    # - 'np.unique' is useful in this regard.
    thresholds = np.unique(classifier_data)
    return thresholds


def compute_classifier_metrics(
    thresholds: np.ndarray, classifier_data: np.ndarray, clf_idx: int
) -> List[np.ndarray]:
    # TODO: Use 'confusion_matrix' and 'lab05b_metrics.classifier_metrics' to compute
    # false positive rate, true positive rate, positive predictive value and f1 score at
    # each threshold in the array of 'thresholds'.
    fprs = np.zeros(thresholds.size)
    tprs = np.zeros(thresholds.size)
    ppvs = np.zeros(thresholds.size)
    f1s = np.zeros(thresholds.size)

    for i, threshold in enumerate(thresholds):
        predictions = classifier_data[:, clf_idx] >= threshold
        cm = confusion_matrix(classifier_data[:, 6], predictions, labels=[1, 0])
        _, _, tpr, fpr, ppv = lab05b_metrics.classifier_metrics(cm)
        fprs[i] = fpr
        tprs[i] = tpr
        ppvs[i] = ppv
        f1s[i] = (
            2 * (ppv * tpr) / (ppv + tpr) if (ppv + tpr) > 0 else 0.0
        )  # F1 score calculation

    return fprs, tprs, ppvs, f1s


def compute_aap(
    precisions: np.ndarray, recalls: np.ndarray
) -> Tuple[np.ndarray, float]:
    # TODO: Compute approximated average precision.
    # Return new precision values 'ap_precisions' (for graph plotting) and the computed AAP value 'aap'.
    ap_precisions = None
    aap = None
    return ap_precisions, aap


def compute_iap(precisions: np.ndarray, recalls: np.ndarray) -> float:
    # TODO: Compute interpolated average precision.
    # Return new precision values 'ap_precisions' (for graph plotting) and the computed IAP value 'iap'.
    ap_precisions = None
    iap = None
    return ap_precisions, iap


def compare_ap(
    prec_linear: Sequence[np.ndarray],
    rec_linear: Sequence[np.ndarray],
    prec_exact: Sequence[np.ndarray],
    rec_exact: Sequence[np.ndarray],
    clf_idx: int,
) -> None:
    # TODO: Finish functions 'computeAAP' and 'computeIAP'.
    # This test will evaluate AAP and IAP for the classifier at index 'clf_idx' from
    # linearly-spaced and exact thresholds.
    aap_prec_lin, aap_lin = compute_aap(prec_linear[clf_idx], rec_linear[clf_idx])
    aap_prec_ex, aap_ex = compute_aap(prec_exact[clf_idx], rec_exact[clf_idx])
    iap_prec_lin, iap_lin = compute_iap(prec_linear[clf_idx], rec_linear[clf_idx])
    iap_prec_ex, iap_ex = compute_iap(prec_exact[clf_idx], rec_exact[clf_idx])

    fig, ax = plt.subplots(1, 4, figsize=(16, 4), subplot_kw={"aspect": "equal"})
    lab05_help.draw_ap_plot(
        ax[0],
        prec_linear[clf_idx],
        aap_prec_lin,
        rec_linear[clf_idx],
        aap_lin,
        "AAP Linspace",
    )
    lab05_help.draw_ap_plot(
        ax[1], prec_exact[clf_idx], aap_prec_ex, rec_exact[clf_idx], aap_ex, "AAP Exact"
    )
    lab05_help.draw_ap_plot(
        ax[2],
        prec_linear[clf_idx],
        iap_prec_lin,
        rec_linear[clf_idx],
        iap_lin,
        "IAP Linspace",
    )
    lab05_help.draw_ap_plot(
        ax[3], prec_exact[clf_idx], iap_prec_ex, rec_exact[clf_idx], iap_ex, "IAP Exact"
    )
    fig.tight_layout()
    plt.show()


def compare_pr(
    prec_linear: Sequence[np.ndarray],
    rec_linear: Sequence[np.ndarray],
    prec_exact: Sequence[np.ndarray],
    rec_exact: Sequence[np.ndarray],
    classifier_data: np.ndarray,
) -> None:
    # TODO: Examine the PR curves for 'linearly-spaced', 'exact' and 'sklearn' thresholds.
    # - 'exact' and 'sklearn' curves should be exactly the same.
    # - Why is the curve based on linearly-spaced thresholds different?
    fig, ax = plt.subplots(1, 3, figsize=(14, 5), subplot_kw={"aspect": "equal"})
    ax: Sequence[plt.Axes]
    # Use these names as plot legend labels.
    names = ["Random", "Clf 1", "Clf 2", "Clf 3", "Clf 4", "Clf 5"]
    # Plot (ax[0].plot) linspace PR into ax[0] for all 6 classifiers.
    for i in range(classifier_data.shape[1] - 1):
        ax[0].plot(rec_linear[i], prec_linear[i], label=names[i])
    # Plot (ax[1].plot) exact PR into ax[1] for all 6 classifiers.
    for i in range(classifier_data.shape[1] - 1):
        ax[1].plot(rec_exact[i], prec_exact[i], label=names[i])
    # Plot (ax[2].plot) sklearn PR into ax[2] for all 6 classifiers.
    for i in range(classifier_data.shape[1] - 1):
        precisions, recalls, thresholds = precision_recall_curve(
            classifier_data[:, 6], classifier_data[:, i]
        )
        ax[2].plot(recalls, precisions, label=names[i])
    lab05_help.set_axes(ax[0], "PR curve (linspace)", "Recall", "Precision")
    lab05_help.set_axes(ax[1], "PR curve (exact)", "Recall", "Precision")
    lab05_help.set_axes(ax[2], "PR curve (sklearn)", "Recall", "Precision")
    fig.tight_layout()
    plt.show()


def compare_roc(
    fprs_linspace: Sequence[np.ndarray],
    tprs_linspace: Sequence[np.ndarray],
    fprs_exact: Sequence[np.ndarray],
    tprs_exact: Sequence[np.ndarray],
    classifier_data: np.ndarray,
) -> None:
    # TODO: Examine the ROC curves for 'linearly-spaced', 'exact' and 'sklearn' thresholds.
    # - 'exact' and 'sklearn' curves should be exactly the same.
    # - Why is the curve based on linearly-spaced thresholds different?
    fig, ax = plt.subplots(1, 3, figsize=(14, 5), subplot_kw={"aspect": "equal"})
    ax: Sequence[plt.Axes]
    names = ["Random", "Clf 1", "Clf 2", "Clf 3", "Clf 4", "Clf 5"]
    # Plot (ax[0].plot) linspace ROC into ax[0] for all 6 classifiers.
    for i in range(classifier_data.shape[1] - 1):
        ax[0].plot(fprs_linspace[i], tprs_linspace[i], label=names[i])
    # Plot (ax[1].plot) exact ROC into ax[1] for all 6 classifiers.
    for i in range(classifier_data.shape[1] - 1):
        ax[1].plot(fprs_exact[i], tprs_exact[i], label=names[i])
    # Plot (ax[2].plot) sklearn ROC into ax[2] for all 6 classifiers.
    # - Use 'sklearn.metrics.roc_curve' to compute fprs and tprs in scikit-learn.
    for i in range(classifier_data.shape[1] - 1):
        fprs, tprs, thresholds = roc_curve(classifier_data[:, 6], classifier_data[:, i])
        ax[2].plot(fprs, tprs, label=names[i])
    lab05_help.set_axes(ax[0], "ROC curve (linspace)", "FPR", "TPR")
    lab05_help.set_axes(ax[1], "ROC curve (exact)", "FPR", "TPR")
    lab05_help.set_axes(ax[2], "ROC curve (sklearn)", "FPR", "TPR")
    fig.tight_layout()
    plt.show()


def compare_f1(
    thresholds_linspace: Sequence[np.ndarray],
    f1s_linspace: Sequence[np.ndarray],
    thresholds_exact: Sequence[np.ndarray],
    f1s_exact: Sequence[np.ndarray],
) -> None:
    # TODO: Examine the F1 curves for 'linearly-sapced' and 'exact' thresholds?
    # - Why do the curves differ?
    # - Which threshold maximises the F1 score?
    fig, ax = plt.subplots(1, 2, figsize=(10, 5), subplot_kw={"aspect": "equal"})
    ax: Sequence[plt.Axes]
    names = ["Random", "Clf 1", "Clf 2", "Clf 3", "Clf 4", "Clf 5"]
    # Plot (ax[0].plot) linspace F1 curve into ax[0] for all 6 classifiers.
    for i in range(len(thresholds_linspace)):
        ax[0].plot(thresholds_linspace[i], f1s_linspace[i], label=names[i])
    # Plot (ax[1].plot) exact F1 curve into ax[1] for all 6 classifiers.
    for i in range(len(thresholds_linspace)):
        ax[1].plot(thresholds_exact[i], f1s_exact[i], label=names[i])
    lab05_help.set_axes(ax[0], "F1 curve (linspace)", "Threshold", "F1")
    lab05_help.set_axes(ax[1], "F1 curve (exact)", "Threshold", "F1")
    fig.tight_layout()
    plt.show()


def compute_linear_thresholds(
    args: argparse.Namespace, classifier_data: np.ndarray
) -> List[np.ndarray]:
    """Computes linear thresholds for all classifiers using 'linear_thresholds'."""
    return [linear_thresholds(args.num_thresholds)] * (classifier_data.shape[1] - 1)


def compute_exact_thresholds(classifier_data: np.ndarray) -> List[np.ndarray]:
    """Computes exact thresholds for all classifiers using 'exact_thresholds'."""
    return [
        exact_thresholds(classifier_data[:, i])
        for i in range(classifier_data.shape[1] - 1)
    ]


def compute_metrics(
    thresholds: Sequence[np.ndarray], classifier_data: np.ndarray
) -> Tuple[List[np.ndarray], ...]:
    """Computes the metrics for all classifiers using 'compute_classifier_metrics'."""
    fprs, tprs, ppvs, f1s = [], [], [], []
    for c_idx in range(classifier_data.shape[1] - 1):
        c_fprs, c_tprs, c_ppvs, c_f1s = compute_classifier_metrics(
            thresholds[c_idx], classifier_data, c_idx
        )
        for m_arr, m in zip([fprs, tprs, ppvs, f1s], [c_fprs, c_tprs, c_ppvs, c_f1s]):
            m_arr.append(m)
    return fprs, tprs, ppvs, f1s


def main(args: argparse.Namespace):
    # Example data
    # Columns 0 - 4 are the output of five different classifiers (probability of belonging
    # to the class 1).
    # Column 5 is the true class.
    roc_data = scipy.io.loadmat("RocInput5.mat")
    roc_data = roc_data["RocInput5"]

    # Create a random classifier. 'args.seed' makes the results reproducible (if you set
    # it to None then the results will be always different).
    generator = np.random.RandomState(args.seed)
    random_classifier = generator.random([roc_data.shape[0]])
    # Add the random classifier to the other ones so we can work with them in unified manner.
    # - NOTE: Now, column 0 is the random classifer, columns 1 - 5 are other classifiers
    #   and column 6 is the true class.
    classifier_data = np.hstack((np.c_[random_classifier], roc_data))

    # Compute linearly-spaced and exact thresholds.
    thresholds_linspace = compute_linear_thresholds(args, classifier_data)
    thresholds_exact = compute_exact_thresholds(classifier_data)

    # Compute metrics at both threshold sets.
    fprs_lin, tprs_lin, ppvs_lin, f1s_lin = compute_metrics(
        thresholds_linspace, classifier_data
    )
    fprs_ex, tprs_ex, ppvs_ex, f1s_ex = compute_metrics(
        thresholds_exact, classifier_data
    )

    if args.task == "pr":
        compare_pr(ppvs_lin, tprs_lin, ppvs_ex, tprs_ex, classifier_data)
    elif args.task == "roc":
        compare_roc(fprs_lin, tprs_lin, fprs_ex, tprs_ex, classifier_data)
    elif args.task == "f1":
        compare_f1(thresholds_linspace, f1s_lin, thresholds_exact, f1s_ex)
    elif args.task == "ap":
        compare_ap(ppvs_lin, tprs_lin, ppvs_ex, tprs_ex, args.ap_clf)
    else:
        raise ValueError("Unrecognised test: '{}'".format(args.task))


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
