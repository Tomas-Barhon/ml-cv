import argparse
from typing import Sequence

import lab07_help
import matplotlib.pyplot as plt
import numpy as np
from sklearn import tree
from sklearn.model_selection import StratifiedKFold, train_test_split

parser = argparse.ArgumentParser()
# You may change the values of the arguments here (default) or in the commandline.
parser.add_argument(
    "--task",
    default="importance",
    type=str,
    choices=["importance", "weighting", "crossval", "pruning"],
    help="Decision tree showcase, one of: 'importance', 'weighting', 'crossval', 'pruning'",
)

parser.add_argument(
    "--max_depth",
    default=5,
    type=int,
    help="The maximum depth of the trained trees.",
)
parser.add_argument(
    "--min_samples_split",
    default=2,
    type=int,
    help="The minimum number of samples required for a node split.",
)
parser.add_argument(
    "--min_samples_leaf",
    default=1,
    type=int,
    help="The minimum number of samples, which has to be present in a leaf.",
)
parser.add_argument(
    "--max_leaf_nodes",
    default=None,
    type=int,
    help="The maximum number of leaf nodes allowed in the tree.",
)
parser.add_argument(
    "--weight_0",
    default=1.0,
    type=float,
    help="Weight of the class 0(edible) in weighted showcase.",
)
parser.add_argument(
    "--weight_1",
    default=100.0,
    type=float,
    help="Weight of the class 1(poisonous) in weighted showcase.",
)
parser.add_argument(
    "--kfold_split",
    default=5,
    type=int,
    help="Number of folds in crossvalidation showcase.",
)
parser.add_argument(
    "--show_crossval_trees",
    default=True,
    action="store_true",
    help="Starts drawing trees from the crossvalidation example.",
)
parser.add_argument(
    "--test_size",
    default=0.2,
    type=float,
    help="Fraction of the data chosen as the testing set.",
)
parser.add_argument(
    "--seed", default=42, type=int, help="Seed for RNG during tree pruning."
)
parser.add_argument(
    "--show_prune_trees",
    default=True,
    action="store_true",
    help="Starts drawing trees from the pruning example.",
)


def importance_showcase(
    args: argparse.Namespace,
    features: np.ndarray,
    labels: np.ndarray,
    names: Sequence[np.ndarray],
    feature_names: Sequence[str],
) -> None:
    # Fit binary tree:
    # TODO: Experiment with the parameters of the decision tree:
    # - max_depth - The maximum depth of the tree (None - no constraint).
    # - min_samples_split - The minimum number of samples required in a node for splitting.
    # - min_samples_leaf - Every leaf has to have at least this many samples.
    # - max_leaf_nodes - Maximum number of leaves (None - no constraint).
    shroom_tree = tree.DecisionTreeClassifier(
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        max_leaf_nodes=args.max_leaf_nodes,
    )
    shroom_tree.fit(features, labels)
    importances = shroom_tree.feature_importances_
    predictions = shroom_tree.predict(features)

    print("=" * 50)
    print("Feature importance summary")
    lab07_help.label_summary(predictions, labels, names)

    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    tree.plot_tree(shroom_tree, ax=ax[0])
    ax[1].bar(np.arange(0, features.shape[1]), importances, width=0.9)
    ax[1].set_title("Feature importance")
    ax[1].set_xticks(range(0, features.shape[1]))
    ax[1].set_xticklabels(feature_names, rotation=90)
    fig.tight_layout()
    plt.show()


def weighted_classes(
    args: argparse.Namespace,
    features: np.ndarray,
    labels: np.ndarray,
    names: Sequence[np.ndarray],
    feature_names: Sequence[str],
) -> None:
    # TODO: Try to change class weights together with tree size limitations from
    # 'importance_showcase' to observe the effect of class weighting on the decision tree
    # classification.
    # - NOTE: scikit-learn is not able to train classifiers with cost matrices (which
    #   would specify the cost of misclassification and allow us to say that FN is worse
    #   than FP).
    weights = {
        0: args.weight_0,  # EDIBLE
        1: args.weight_1,  # POISONOUS
    }
    shroom_tree = tree.DecisionTreeClassifier(
        class_weight=weights,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        max_leaf_nodes=args.max_leaf_nodes,
    )
    shroom_tree.fit(features, labels)
    predictions = shroom_tree.predict(features)

    print("=" * 50)
    print("Weighted classes summary")
    lab07_help.label_summary(predictions, labels, names)

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    tree.plot_tree(shroom_tree, ax=ax)
    fig.tight_layout()
    plt.show()


def cross_validation(
    args: argparse.Namespace,
    features: np.ndarray,
    labels: np.ndarray,
    names: Sequence[np.ndarray],
    feature_names: Sequence[str],
) -> None:
    # K-fold crossvalidation with summary printed for the validation set.
    kf = StratifiedKFold(args.kfold_split, shuffle=True)

    print("=" * 50)
    print("Crossvalidation tree summary")

    for train_indices, validation_indices in kf.split(features, labels):
        # TODO: Observe the changes in validation performance with different values of
        # arguments.
        shroom_tree = tree.DecisionTreeClassifier(
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            max_leaf_nodes=args.max_leaf_nodes,
        )
        shroom_tree.fit(features[train_indices], labels[train_indices])

        # TODO: Analyse the produced tree on validation data, use 'tree.plot_tree' and
        # 'lab07_help.label_summary'.
        # - You can use 'args.show_crossval_trees' to enable/disable plotting of trees.
        predictions = shroom_tree.predict(features[validation_indices])
        print("=" * 50)
        lab07_help.label_summary(predictions, labels[validation_indices], names)


def pruning(
    args: argparse.Namespace,
    features: np.ndarray,
    labels: np.ndarray,
    names: Sequence[np.ndarray],
    feature_names: Sequence[str],
) -> None:
    # Split the data into a training and testing set.
    generator = np.random.RandomState(args.seed)
    features_train, features_test, labels_train, labels_test = train_test_split(
        features,
        labels,
        test_size=args.test_size,
        stratify=labels,
        random_state=generator,
    )

    print("=" * 50)
    print("Pruning based on cost-complexity summary")

    # TODO: Try different parameters and class weights.
    # - Start with class weights 1.0 and 1.0, default is 1.0 and 100.0
    weights = {
        0: args.weight_0,  # EDIBLE
        1: args.weight_1,  # POISONOUS
    }
    shroom_tree = tree.DecisionTreeClassifier(
        class_weight=weights,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        max_leaf_nodes=args.max_leaf_nodes,
        random_state=generator,
    )
    # Find alphas which cause cost complexity pruning.
    path = shroom_tree.cost_complexity_pruning_path(features_train, labels_train)
    ccp_alphas, impurities = path.ccp_alphas, path.impurities

    for ccp_alpha, impurity in zip(ccp_alphas, impurities):
        clf = tree.DecisionTreeClassifier(
            class_weight=weights,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            max_leaf_nodes=args.max_leaf_nodes,
            random_state=generator,
            ccp_alpha=ccp_alpha,
        )
        clf.fit(features_train, labels_train)

        # TODO: Analyse the produced tree on the test data, use 'tree.plot_tree' and
        # 'lab07_help.label_summary'.
        # - You can use 'args.show_prune_trees' to enable/disable plotting of trees.
        predictions = clf.predict(features_test)
        print("=" * 50)
        print(
            f"Summary of tree with impurity: {impurity:.5f} pruned by alpha: {ccp_alpha:.5f}"
        )
        lab07_help.label_summary(predictions, labels_test, names)


def main(args: argparse.Namespace) -> None:
    # Loads the full mushroom dataset from Lab02.
    # - 'shrooms' contains categorical features and labels from the dataset.
    # - 'names' contains names of the feature values.
    # - 'feature_names' contains names of the features.
    shrooms, names, feature_names = lab07_help.load_shrooms("shrooms_string.txt")
    features = shrooms[:, 1:]
    labels = shrooms[:, 0]

    tasks = {
        "importance": importance_showcase,
        "weighting": weighted_classes,
        "crossval": cross_validation,
        "pruning": pruning,
    }
    if not args.task in tasks.keys():
        raise ValueError(f"Unrecognised task: {args.task}!")
    # TODO: Try changing arguments and observe the effect on feature importance
    # (task 'importance').
    # TODO: Try changing the class weight and observe the effect on misclassification
    # rate (task 'weighting').
    # TODO: Observe the effect of tree parameters on cross-validation performance
    # (task 'crossval').
    # TODO: Observe pruning by increasing cost-complexity alpha (task 'pruning').
    # - All nodes with alpha value lower than the given ccp_alpha are pruned.
    tasks[args.task](args, features, labels, names, feature_names)


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
