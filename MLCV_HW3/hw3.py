from __future__ import annotations

import argparse
import lzma
import pickle
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import seaborn
import sklearn.ensemble
import sklearn.feature_selection
import sklearn.model_selection
import sklearn.neighbors
import sklearn.pipeline
import sklearn.tree
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class DataStorage:
    FEATURES_KEY = "segmentation_features"
    LABELS_KEY = "segmentation_labels_num"
    FEATURE_NAMES_KEY = "feature_names"

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        feature_names: np.ndarray = None,
        label_names: Sequence[str] = None,
    ) -> None:
        """
        Initialises the instance with data arrays.

        Arguments:
        - 'features' - Data feature values.
        - 'labels' - Data labels.
        - 'feature_names' - The names of the features.
        - 'label_names' - The names of the class labels.
        """
        self.features = features
        self.data_count: int = self.features.shape[0]
        self.feature_count: int = self.features.shape[1]
        self.labels = labels
        self.feature_names = feature_names
        self.label_names = label_names

    def get_subset(self, indices: np.ndarray) -> DataStorage:
        """
        Creates a new instance of this class with a subset of the data at the given indices.

        Arguments:
        - 'indices' - Indices to the subset of the data.

        Returns:
        - New instance of the class with data selected according to 'indices'.
        """
        return DataStorage(
            self.features[indices],
            self.labels[indices],
            self.feature_names,
            self.label_names,
        )

    @classmethod
    def from_file(cls, data_path: Path) -> DataStorage:
        """
        Loads the data from the given file.

        Arguments:
        - 'data_path' - Path to the file with the segmentation data.

        Returns:
        - An instance of this class with the data from the given file.
        """
        # Load the matlab file.
        data = scipy.io.loadmat(data_path)
        # Extract the feature values.
        features: np.ndarray = data[DataStorage.FEATURES_KEY]
        # Numerical labels in 1D array starting at index 0.
        labels: np.ndarray = (data[DataStorage.LABELS_KEY] - 1).ravel()
        # Extract the feature names - this is a nested array.
        feature_names: np.ndarray = data[DataStorage.FEATURE_NAMES_KEY]
        # Names of the classes from 0 to 6.
        label_names: List[str] = [
            "BRICKFACE",
            "CEMENT",
            "FOLIAGE",
            "GRASS",
            "PATH",
            "SKY",
            "WINDOW",
        ]
        return cls(features, labels, feature_names, label_names)


class DataAnalysis:
    def __init__(self, rng: np.random.RandomState, args: argparse.Namespace) -> None:
        """
        Initialises the base class for data analysis classes.

        Arguments:
        - 'rng' - Random number generator for reproducible behaviour.
        - 'args' - Script arguments (passed down from the evaluator during evaluation).
        """
        self._rng = rng
        self._args = args

    def save(self, path: Union[Path, str], model: object) -> None:
        """
        Saves the given object, possibly a model or a list of models using pickle.

        Arguments:
        - 'path' - Path with the file name where the given object will be saved.
        - 'model' - Object to save using pickle.
        """
        with lzma.open(path, "wb") as model_file:
            pickle.dump(model, model_file)

    def load(self, path: Union[Path, str]) -> object:
        """
        Loads the pickled object from the given file.

        Arguments:
        - 'path' - Path with the file name to load.

        Returns:
        - 'The unpickled object.'
        """
        with lzma.open(path, "rb") as model_file:
            model = pickle.load(model_file)
        return model

    def save_plot(self, figure: plt.Figure, filename: str) -> None:
        """helper for saving plots"""
        plot_dir = Path(__file__).resolve().parent / "plots"
        plot_dir.mkdir(exist_ok=True)
        figure.savefig(plot_dir / filename, dpi=180, bbox_inches="tight")
        plt.show()
        plt.close(figure)


# creating custom sklearn transformer ensures no leakage in cross validation
class CorrelationMISelector(TransformerMixin, BaseEstimator):
    """Custom feature selector removing features with low variance, highly correlated features
    and selecting the ones with highest mutual information with the labels."""

    def __init__(
        self,
        variance_threshold: float = 0.01,
        correlation_threshold: float = 0.8,
        random_state: int | None = None,
    ) -> None:
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> CorrelationMISelector:
        # sklearn's validation for shapes
        X, y = validate_data(self, X, y)
        # variance removal
        self.variance_selector_ = sklearn.feature_selection.VarianceThreshold(
            threshold=self.variance_threshold
        ).fit(X)
        # reduce
        candidates = np.arange(X.shape[1])[self.variance_selector_.get_support()]
        reduced_features = self.variance_selector_.transform(X)

        # mutual info sklearn
        self.mi_scores_ = sklearn.feature_selection.mutual_info_classif(
            X, y, discrete_features=False, random_state=self.random_state
        )
        candidate_mi = self.mi_scores_[candidates]
        # higher mi wins conflict
        ranked = sorted(
            range(len(candidates)), key=lambda index: (-candidate_mi[index], index)
        )
        retained = []
        if len(candidates) > 1:
            correlations = np.corrcoef(reduced_features, rowvar=False)
            # go over pairs
            for index in ranked:
                if all(
                    abs(correlations[index, other]) <= self.correlation_threshold
                    for other in retained
                ):
                    retained.append(index)
        else:
            retained = ranked

        # save the selected feature indices in their original column order.
        self.selected_indices_ = np.asarray(
            sorted(int(candidates[index]) for index in retained), dtype=int
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        # check if fit happened and use selected indices
        check_is_fitted(self, "selected_indices_")
        X = validate_data(self, X, reset=False)
        return X[:, self.selected_indices_]


class FeatureAnalysis(DataAnalysis):
    CORRELATION_THRESHOLD = 0.8

    def __init__(self, rng: np.random.RandomState, args: argparse.Namespace) -> None:
        """
        Initialises the class for feature analysis and transformation.

        Arguments:
        - 'rng' - Random number generator for reproducible behaviour.
        - 'args' - Script arguments (passed down from the evaluator during evaluation).
        """
        super().__init__(rng, args)
        self._selector: CorrelationMISelector | None = None

    def create_selector(self, random_state: int) -> CorrelationMISelector:
        """create selector for analysis"""
        return CorrelationMISelector(
            correlation_threshold=self.CORRELATION_THRESHOLD,
            random_state=random_state,
        )

    def fit(self, data: DataStorage) -> None:
        """Fit feature selection on the given data."""
        self._selector = self.create_selector(int(self._rng.randint(0, 10000)))
        self._selector.fit(data.features, data.labels)

    def transform(self, data: DataStorage) -> np.ndarray:
        """Apply the feature selection learned during fit."""
        if self._selector is None:
            raise ValueError("Feature selector is not fitted yet.")
        return self._selector.transform(data.features)

    def _plot_feature_scores(
        self,
        before: np.ndarray,
        mi: np.ndarray,
        before_names: Sequence[str],
        after_names: Sequence[str],
        selected_indices: np.ndarray,
    ) -> None:
        # plot var and MI scores before and after feature selection
        variances = np.var(before, axis=0)
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        for row, (stage, names, indices) in enumerate(
            (
                ("Before", before_names, np.arange(before.shape[1])),
                ("After", after_names, selected_indices),
            )
        ):
            for ax, values, metric in zip(
                axes[row],
                (variances[indices], mi[indices]),
                ("Variance", "Mutual information"),
            ):
                ax.bar(range(len(names)), values)
                ax.set_title(f"{metric} {stage.lower()} feature selection")
                ax.set_ylabel(metric)
                ax.set_xticks(range(len(names)), names, rotation=45, ha="right")

        for column in range(2):
            upper = max(axes[0, column].get_ylim()[1], axes[1, column].get_ylim()[1])
            axes[0, column].set_ylim(0, upper)
            axes[1, column].set_ylim(0, upper)
        fig.tight_layout()
        self.save_plot(fig, "feature_scores.png")

    def _plot_correlations(
        self,
        before: np.ndarray,
        after: np.ndarray,
        before_names: Sequence[str],
        after_names: Sequence[str],
    ) -> None:
        # plot correlation matrices before and after feature selection
        fig, axes = plt.subplots(1, 2, figsize=(22, 11))
        for ax, (stage, features, names) in zip(
            axes, (("Before", before, before_names), ("After", after, after_names))
        ):
            # only nonconstant features
            nonconstant = np.var(features, axis=0) > 0
            correlation_names = [name for name, keep in zip(names, nonconstant) if keep]
            if len(correlation_names) == 1:
                correlations = np.array([[1.0]])
            else:
                correlations = np.corrcoef(features[:, nonconstant], rowvar=False)
            seaborn.heatmap(
                correlations,
                xticklabels=correlation_names,
                yticklabels=correlation_names,
                vmin=-1,
                vmax=1,
                center=0,
                cmap="coolwarm",
                square=True,
                ax=ax,
            )
            ax.set_title(f"Correlation {stage.lower()} feature selection")
            ax.tick_params(axis="x", labelrotation=90)
        fig.tight_layout()
        self.save_plot(fig, "feature_correlations.png")

    def analyze(self, train_data_path: Path) -> None:
        """Implementation of feature analysis."""
        data: DataStorage = DataStorage.from_file(train_data_path)
        # get names in correct format
        feature_names = [
            str(np.asarray(entry).ravel()[0]) for entry in data.feature_names.ravel()
        ]
        self.fit(data)
        # select features on train
        selected_features = self.transform(data)
        # get masks of each step
        assert self._selector is not None
        variance_mask = self._selector.variance_selector_.get_support()
        selected_indices = self._selector.selected_indices_
        selected_names = np.asarray(feature_names)[selected_indices].tolist()
        print(
            f"Variance filter retained {int(sum(variance_mask))} "
            f"of {len(feature_names)} features"
        )
        print(
            f"Correlation filter retained {len(selected_names)} features "
            f"(removing redundant pairs with |r| > {self.CORRELATION_THRESHOLD})"
        )
        print(f"Retained {len(selected_names)} of {len(feature_names)} features")
        selected_set = set(selected_indices)
        removed_names = [
            name
            for index, name in enumerate(feature_names)
            if index not in selected_set
        ]
        print(f"Removed: {removed_names}")

        # run plotting helpers
        self._plot_feature_scores(
            data.features,
            self._selector.mi_scores_,
            feature_names,
            selected_names,
            selected_indices,
        )
        self._plot_correlations(
            data.features, selected_features, feature_names, selected_names
        )


class ClusterAnalysis(DataAnalysis):
    def analyze(self, train_data_path: Path) -> None:
        """Implementation of cluster analysis."""
        data: DataStorage = DataStorage.from_file(train_data_path)

        # normalize the features to have zero mean and unit variance
        data.features = sklearn.preprocessing.StandardScaler().fit_transform(
            data.features
        )
        best_result = (None, -1.0)
        cluster_counts = []
        inertias = []
        silhouettes = []
        # PCA is only for the 3D plots
        pca = sklearn.decomposition.PCA(n_components=3)
        reduced_features = pca.fit_transform(data.features)
        print(
            f"3D PCA explains {np.sum(pca.explained_variance_ratio_):.1%} of variance"
        )
        # we go across 2 to 20 clusters and plot using PCA in 3D.
        # in each step we calculate intra sum of squares
        # we use the sklearn silhouette_score to find the best number of clusters
        for n_clusters in range(2, 21):
            kmeans = sklearn.cluster.KMeans(
                n_clusters=n_clusters,
                n_init=20,
                random_state=int(self._rng.randint(0, 10000)),
            )
            kmeans.fit(data.features)
            labels = kmeans.labels_
            inertia = kmeans.inertia_
            silhouette_avg = sklearn.metrics.silhouette_score(
                data.features, labels, metric="euclidean"
            )
            best_result = max(
                best_result, (n_clusters, silhouette_avg), key=lambda x: x[1]
            )
            cluster_counts.append(n_clusters)
            inertias.append(inertia)
            silhouettes.append(silhouette_avg)
            print(
                f"Number of clusters: {n_clusters}, Inertia: {inertia:.4f}, Silhouette score: {silhouette_avg:.4f}"
            )

            # 3d plot the data after pca
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection="3d")
            scatter = ax.scatter(
                reduced_features[:, 0],
                reduced_features[:, 1],
                reduced_features[:, 2],
                c=labels,
                cmap="viridis",
                s=50,
            )
            # rotate
            ax.view_init(elev=30, azim=45)

            ax.set_title(f"KMeans Clustering with {n_clusters} Clusters")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_zlabel("PC3")
            legend1 = ax.legend(*scatter.legend_elements(), title="Clusters")
            ax.add_artist(legend1)
            self.save_plot(fig, f"clusters_k{n_clusters:02d}.png")

        print(f"Best k by silhouette: {best_result[0]} (score={best_result[1]:.4f})")

        # plot inertia and silhouette score across cluster counts
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].plot(cluster_counts, inertias, marker="o")
        axes[0].set_title("K-means inertia")
        axes[0].set_xlabel("Number of clusters")
        axes[0].set_ylabel("Within-cluster sum of squares")
        axes[1].plot(cluster_counts, silhouettes, marker="o")
        axes[1].plot(
            [best_result[0]],
            [best_result[1]],
            marker="*",
            markersize=14,
            label=f"Best: k={best_result[0]}",
        )
        axes[1].set_title("Silhouette score")
        axes[1].set_xlabel("Number of clusters")
        axes[1].set_ylabel("Mean silhouette score")
        axes[1].legend()
        fig.tight_layout()
        self.save_plot(fig, "clustering_model_selection.png")


class ModelAnalysis(DataAnalysis):
    def __init__(
        self,
        rng: np.random.RandomState,
        args: argparse.Namespace,
        evaluate_on_train: bool = False,
    ) -> None:
        """
        Initialises the class for machine learning model analysis.

        Arguments:
        - 'rng' - Random number generator for reproducible behaviour.
        - 'args' - Script arguments (passed down from the evaluator during evaluation).
        - 'evaluate_on_train' - Whether the implementation should be tested on the train data.
        """
        super().__init__(rng, args)
        self._evaluate_on_train = evaluate_on_train
        self._feature_processor = FeatureAnalysis(self._rng, self._args)

    def train(self, data_path: Path, search: bool = False) -> None:
        """Implementation of model training and parameter search."""
        data: DataStorage = DataStorage.from_file(data_path)
        if not self._evaluate_on_train:
            self._train_data = data
        else:
            # Split for the 'pipeline' task.
            # - You can create a subset of 'DataStorage' by calling 'data.get_subset' with
            #   an array of indices.
            # - To randomize the selected indices, you can use 'self._rng.permmutation()'
            # do the split
            train, test = np.split(
                self._rng.permutation(data.data_count),
                [int(data.data_count * 0.8)],
            )
            self._train_data = data.get_subset(train)
            self._test_data = data.get_subset(test)

        # written manually
        best_hypers = {
            "RandomForest": {
                "estimator__max_depth": None,
                "estimator__min_samples_split": 2,
                "estimator__n_estimators": 200,
                "estimator__random_state": 7270,
            },
            "DecisionTree": {
                "estimator__max_depth": None,
                "estimator__min_samples_split": 2,
                "estimator__random_state": 7270,
            },
            "KNN": {
                "estimator__algorithm": "auto",
                "estimator__n_neighbors": 3,
                "estimator__weights": "distance",
            },
        }

        classifiers = {
            "RandomForest": sklearn.ensemble.RandomForestClassifier(),
            "DecisionTree": sklearn.tree.DecisionTreeClassifier(),
            "KNN": sklearn.neighbors.KNeighborsClassifier(),
        }

        random_state = int(self._rng.randint(0, 10000))

        # put into pipeline with feature selection
        models = {
            name: sklearn.pipeline.Pipeline(
                [
                    ("features", self._feature_processor.create_selector(random_state)),
                    ("estimator", classifier),
                ]
            )
            for name, classifier in classifiers.items()
        }
        # hyperparameters we are trying
        hypers_grid = {
            "RandomForest": {
                "estimator__random_state": [random_state],
                "estimator__n_estimators": [50, 100, 200],
                "estimator__max_depth": [None, 10, 20],
                "estimator__min_samples_split": [2, 5, 10],
            },
            "DecisionTree": {
                "estimator__random_state": [random_state],
                "estimator__max_depth": [None, 10, 20],
                "estimator__min_samples_split": [2, 5, 10],
            },
            "KNN": {
                "estimator__n_neighbors": [3, 5, 7],
                "estimator__weights": ["uniform", "distance"],
                "estimator__algorithm": ["auto", "ball_tree", "kd_tree"],
            },
        }

        if search:
            for model_name, model in models.items():
                # create target balanced folds
                cv = sklearn.model_selection.StratifiedKFold(
                    n_splits=5, shuffle=True, random_state=random_state
                )
                grid_search = sklearn.model_selection.GridSearchCV(
                    model,
                    hypers_grid[model_name],
                    scoring="accuracy",
                    cv=cv,
                    n_jobs=-1,
                )
                grid_search.fit(
                    self._train_data.features,
                    self._train_data.labels,
                )
                # extract best results print, save
                best_hypers[model_name] = grid_search.best_params_
                print(
                    f"Best hyperparameters for {model_name}: {grid_search.best_params_}"
                )
                print(
                    f"Best cross-validation accuracy for {model_name}: {grid_search.best_score_:.4f}"
                )
                # no need to refit grid search has refit default true
                best_model = grid_search.best_estimator_
                self.save(f"{model_name}_best_model.xz", best_model)
        else:
            # just use hardcoded best hypers
            for model_name, model in models.items():
                model.set_params(**best_hypers[model_name])
                model.fit(self._train_data.features, self._train_data.labels)
                self.save(f"{model_name}_best_model.xz", model)

    def evaluate(self, data_path: Path) -> None:
        """Evaluate saved pipelines, including their fitted feature selection."""
        data: DataStorage = DataStorage.from_file(data_path)
        if not self._evaluate_on_train:
            # Evaluating on the loaded data.
            self._test_data = data
        else:
            # We stored the test subset to 'self._test_data' in the train function.
            pass
        model_names = ["RandomForest", "DecisionTree", "KNN"]
        plot_suffix = "pipeline" if self._evaluate_on_train else "evaluate"
        confusion_matrices = {}
        model_metrics = {}

        # go over models, load, predict
        # calc accuracy, confusion matrix, macro precision and recall
        for model_name in model_names:
            model = self.load(f"{model_name}_best_model.xz")
            predictions = model.predict(self._test_data.features)
            accuracy = np.mean(predictions == self._test_data.labels)
            print(
                f"Accuracy of {model_name} on test data: {accuracy:.4f} "
                f"({np.sum(predictions == self._test_data.labels)}/{self._test_data.data_count})"
            )
            confusion_matrix = sklearn.metrics.confusion_matrix(
                self._test_data.labels,
                predictions,
                labels=np.arange(len(self._test_data.label_names)),
            )
            confusion_matrices[model_name] = confusion_matrix
            # calc macro precision and recall
            precision = sklearn.metrics.precision_score(
                self._test_data.labels,
                predictions,
                average="macro",
                zero_division=0,
            )
            recall = sklearn.metrics.recall_score(
                self._test_data.labels,
                predictions,
                average="macro",
                zero_division=0,
            )
            model_metrics[model_name] = {"precision": precision, "recall": recall}
            print(
                f"{model_name} macro precision: {precision:.4f}, macro recall: {recall:.4f}"
            )

        # plot confusion matrices and add labels of metrics
        fig, ax = plt.subplots(1, 3, figsize=(18, 6))
        for i, model_name in enumerate(model_names):
            precision = model_metrics[model_name]["precision"]
            recall = model_metrics[model_name]["recall"]
            ax[i].set_title(
                f"Confusion matrix for {model_name}\n"
                f"Macro P={precision:.4f}, R={recall:.4f}"
            )
            seaborn.heatmap(
                confusion_matrices[model_name],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=self._test_data.label_names,
                yticklabels=self._test_data.label_names,
                ax=ax[i],
            )
            ax[i].set_xlabel("Predicted label")
            ax[i].set_ylabel("True label")
        fig.tight_layout()
        self.save_plot(fig, f"confusion_matrices_{plot_suffix}.png")

        # compare the classifiers by macro-averaged precision and recall
        fig, ax = plt.subplots(figsize=(8, 6))
        for model_name in model_names:
            metrics = model_metrics[model_name]
            ax.scatter(
                [metrics["recall"]], [metrics["precision"]], s=90, label=model_name
            )
        ax.set_title("Macro precision–recall comparison")
        ax.set_xlabel("Macro recall")
        ax.set_ylabel("Macro precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        self.save_plot(fig, f"precision_recall_{plot_suffix}.png")


if __name__ == "__main__":
    storage = DataStorage.from_file("./MLCV_HW3/segmentation_data.mat")
    print(f"Data count: {storage.data_count}, Feature count: {storage.feature_count}")
    print(
        f"Features shape: {storage.features.shape}, Labels shape: {storage.labels.shape}"
    )
    print(f"Feature names: {storage.feature_names}, Label names: {storage.label_names}")
    print(storage.features[0], storage.labels[0])
    feature_analyzer = FeatureAnalysis(np.random.RandomState(42), None)
    feature_analyzer.analyze(Path("./MLCV_HW3/segmentation_data.mat"))

    cluster_analyzer = ClusterAnalysis(np.random.RandomState(42), None)
    cluster_analyzer.analyze(Path("./MLCV_HW3/segmentation_data.mat"))

    model_analyzer = ModelAnalysis(np.random.RandomState(42), None, True)
    model_analyzer.train(Path("./MLCV_HW3/segmentation_data.mat"), search=False)
    model_analyzer.evaluate(Path("./MLCV_HW3/segmentation_data.mat"))
