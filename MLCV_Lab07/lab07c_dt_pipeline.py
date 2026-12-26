
from typing import List
import argparse
import itertools
import numpy as np
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import sklearn.tree
import sklearn.model_selection
import lab07_help

parser = argparse.ArgumentParser()
# You may change the values of the arguments here (default) or in the commandline.
parser.add_argument(
    "--task", default="boundary", type=str, choices=["boundary", "crossval"],
    help=(
        "Executed task: 'boundary' for DT boundary visualisation or 'crossval' for best "
        "tree selection."
    )
)
parser.add_argument(
    "--seed", default=None, type=int, help="Seed for data generation."
)
parser.add_argument(
    "--points", default=50, type=int, help="Number of points generated for each class."
)
parser.add_argument(
    "--max_depth", default=None, type=int, help="The maximum depth of the trained trees."
)
parser.add_argument(
    "--min_samples_split", default=2, type=int,
    help="The minimum number of samples required fro a node split."
)
parser.add_argument(
    "--min_samples_leaf", default=1, type=int,
    help="The minimum number of samples, which has to be present in a leaf."
)
parser.add_argument(
    "--max_leaf_nodes", default=None, type=int,
    help="The maximum number of leaf nodes allowed in the tree."
)
parser.add_argument(
    "--weight_0", default=1.0, type=float, help="Weight of the class 0 in weighted showcase."
)
parser.add_argument(
    "--weight_1", default=100.0, type=float, help="Weight of the class 1 in weighted showcase."
)
parser.add_argument(
    "--kfold_split", default=5, type=int, help="Number of folds KFold split in cross-validation."
)

def error_rate(label_true : np.ndarray, label_predict : np.ndarray) -> float:
    # Error rate computation.
    return 1 - np.sum(np.asarray(label_true == label_predict, float)) / label_predict.size

def visualize_boundary(args : argparse.Namespace) -> None:
    generator = np.random.RandomState(args.seed)
    # Let's generate the data.
    mu1, mu2 = [1, 1], [3, 3]
    sigma1, sigma2 = [[1, -1], [-1, 2]], [[1, 0], [0, 1]]
    data, labels = lab07_help.generate_data(
        generator, args.points, [mu1, mu2], [sigma1, sigma2], [0, 1]
    )

    # TODO: Fit decision tree classifier and play with the parameters.
    tree = None
    
    # Grid data for boundary visualisation.
    r_dots = np.linspace(np.min(data[:, 0]) - 0.5, np.max(data[:, 0]) + 0.5, 500)
    c_dots = np.linspace(np.min(data[:, 1]) - 0.5, np.max(data[:, 1]) + 0.5, 500)
    rr, cc = np.meshgrid(r_dots, c_dots)
    mesh_data = np.vstack([rr.ravel(), cc.ravel()]).T

    # Predictions of the grid data.
    predictions = tree.predict(mesh_data)

    # Data visualisation.
    fig, ax = plt.subplots(1, 2, figsize=(14, 8), subplot_kw={'aspect': 'equal'})
    ax : List[plt.Axes]
    sklearn.tree.plot_tree(tree, ax=ax[0])
    ax[1].scatter(
        data[labels==0, 0], data[labels==0, 1],
        edgecolors='r', marker='o', facecolors='none', s=20, linewidths=1.5
    )
    ax[1].scatter(
        data[labels==1, 0], data[labels==1, 1],
        edgecolors='b', marker='s', facecolors='none', s=20, linewidths=1.5
    )
    ax[1].pcolormesh(
        rr, cc, predictions.reshape(rr.shape),
        cmap=ListedColormap(['r', 'b']), alpha=0.25, shading="auto"
    )
    fig.tight_layout()
    plt.show()

def best_tree_selection(args : argparse.Namespace) -> None:
    generator = np.random.RandomState(args.seed)
    # Let's generate the data.
    mu1, mu2 = [1, 1], [3, 3]
    sigma1, sigma2 = [[1, -1], [-1, 2]], [[1, 0], [0, 1]]
    data, labels = lab07_help.generate_data(
        generator, args.points, [mu1, mu2], [sigma1, sigma2], [0, 1]
    )

    # TODO: Split data and labels into training and validation sets. Then, do
    # cross-validation to select the best model parameters - create sets of parameters for
    # a decision tree, compute cross-validation error for each set of parameters and
    # select the parameters with the samllest error.
    # NOTE: This is, effectively, an implementation of 'sklearn.model_selection.GridSearchCV'
    # - These tools are used to choose the best model and its parameters for a given dataset.
    # - To create all possible combinations of parameters and avoid nested for loops you
    #   can use 'itertools.product'.
    kf = sklearn.model_selection.KFold(args.kfold_split)
    tree_params = {
        "weights" : [(1.0, 10.0), (10.0, 1.0), (1.0, 1.0)], # Weights
        "max_depth" : [2, 3, 4, 5, 6, 7, 8], # Max depth
        "min_split" : [2, 3, 4, 5, 6], # Min samples split
        "min_leaf" : [1, 2, 4, 6, 8], # Min samples leaf
        "max_leaf_nodes" : [4, 5, 6, 7, 8], # Max leaf nodes
    }
    options = itertools.product(
        tree_params["weights"],
        tree_params["max_depth"],
        tree_params["min_split"],
        tree_params["min_leaf"],
        tree_params["max_leaf_nodes"]
    )
    options = [params for params in options]
    errs = np.zeros(len(options))
    trees = []

    # TODO: Run the CV search here and select the best tree.

    best_err = None
    best_params = None

    print(f"Smallest mean validation error: {best_err}")
    print(f"Selected params: {best_params}")

    # TODO: Train a decision tree model with the best parameters on all 'data'. Next,
    # generate test data, predict labels for test data and compare the validation and
    # test errors.
    best_tree = None

    test_data, test_labels = lab07_help.generate_data(
        generator, args.points, [mu1, mu2], [sigma1, sigma2], [0, 1]
    )
    # Predict the test data using the best tree.
    predictions = best_tree.predict(test_data)
    err = error_rate(test_labels, predictions)

    print(f"Test set error rate: {err}")

def main(args : argparse.Namespace):
    tasks = {
        "boundary" : visualize_boundary,
        "crossval" : best_tree_selection,
    }
    if args.task not in tasks.keys():
        raise ValueError(f"Unrecognised task: '{args.task}'!")
    tasks[args.task](args)

if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
