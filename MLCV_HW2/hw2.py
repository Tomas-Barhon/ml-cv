import argparse
from typing import Dict

import numpy as np
import sklearn.model_selection
from scipy.stats import chi2, norm, t
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

parser = argparse.ArgumentParser()
# You may change the values of the arguments here (default) or in the commandline.
parser.add_argument(
    "--example", default=42, type=int, help="Example argument for your tests."
)


class Results:
    """Result value names used by the solution and the evaluator."""

    ERR_NB = "err_nb"
    ERR_KNN = "err_knn"
    DIFF_ERR = "diff_err"
    CRIT_VALUE = "crit_value"
    HALF_INTERVAL = "half_interval"
    REJECT_H0 = "reject_h0"
    SE = "se"
    DIFF_MEAN = "diff_mean"
    M = "m"
    DENOMINATOR = "denominator"


class ErrorTest:
    """Base class used to remove repetition of storing arguments."""

    def __init__(
        self,
        confidence_alpha: float,
        knn_k: int,
        knn_metric: str,
        knn_metric_params: dict,
    ) -> None:
        self.confidence_alpha = confidence_alpha
        self.knn_k = knn_k
        self.knn_metric = knn_metric
        self.knn_metric_params = knn_metric_params


class IndependentTest(ErrorTest):
    """Class implementing the basic independent difference in error hypothesis test."""

    def __init__(
        self,
        confidence_alpha: float,
        knn_k: int,
        knn_metric: str,
        knn_metric_params: dict,
    ) -> None:
        super().__init__(confidence_alpha, knn_k, knn_metric, knn_metric_params)

    def compute(
        self, train_set: Dict[str, np.ndarray], test_set: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        This function evaluates the actual independent hypothesis test for error
        difference between two classifiers.

        Arguments:
        - 'train_set' - Dictionary with data intended for training of the classifiers.
                        Values with keys 'data_nb' and 'labels_nb' are intended for naive
                        bayes, whereas 'data_knn' and 'labels_knn' are for K nearest
                        neighbours.
        - 'test_set' - Dictionary with data intended for testing of the classifiers.
                       Values with keys 'data_nb' and 'labels_nb' are intended for naive
                       bayes, whereas 'data_knn' and 'labels_knn' are for K nearest
                       neighbours.

        Returns:
        - Dictionary of variables computed through the hypothesis test with the following
          values:
          - 'ERR_NB' - Classification error of the Naive Bayes classifier.
          - 'ERR_KNN' - Classification error of the K nearest neighbours classifier.
          - 'DIFF_ERR' - The difference of errors between NB and KNN.
          - 'CRIT_VALUE' - Critical value of the normal distribution for
                           'self.confidence_alpha'.
          - 'HALF_INTERVAL' - Half of the true error confidence interval (the +- part
                              of the formulae)
          - 'REJECT_H0' - (bool) Whether we can reject the hypothesis H0 that
                          the classifiers have the same error rate.
        """
        # TODO: Implement the computation of the independent hypothesis test (presentation
        # MLCV_5_new.pdf, slides 31, 32).
        # - Train 'GaussianNB' and 'KNeighborsClassifier' using data given in 'train_set'.
        #   - Our zero hypothesis H0 is that these classifiers are equally good, i.e.
        #     the difference in their error is 0.
        # - The error of the classifiers should be computed from their performance on
        #   the 'test_set'.
        # - Use 'norm.ppf' to get the critical value of the normal distribution.
        # - Return a dictionary of the values specified above. The expected return
        #   structure is written for you.
        nb = GaussianNB()
        knn = KNeighborsClassifier(
            self.knn_k, metric=self.knn_metric, metric_params=self.knn_metric_params
        )

        nb_fitted = nb.fit(train_set["data_nb"], train_set["labels_nb"])
        knn_fitted = knn.fit(train_set["data_knn"], train_set["labels_knn"])

        err_nb = 1 - nb_fitted.score(test_set["data_nb"], test_set["labels_nb"])
        err_knn = 1 - knn_fitted.score(test_set["data_knn"], test_set["labels_knn"])

        crit_value = norm.ppf(1 - self.confidence_alpha / 2)
        diff_err = err_nb - err_knn

        half_interval = crit_value * np.sqrt(
            (err_nb * (1 - err_nb) / len(test_set["data_nb"]))
            + (err_knn * (1 - err_knn) / len(test_set["data_knn"]))
        )

        reject_h0 = abs(diff_err) > half_interval

        return {
            Results.ERR_NB: err_nb,
            Results.ERR_KNN: err_knn,
            Results.DIFF_ERR: diff_err,
            Results.CRIT_VALUE: crit_value,
            Results.HALF_INTERVAL: half_interval,
            Results.REJECT_H0: reject_h0,
        }


class PairedTTest(ErrorTest):
    """Class implementing the paired t-test for error difference between classifiers."""

    def __init__(
        self,
        paired_k_splits: int,
        confidence_alpha: float,
        knn_k: int,
        knn_metric: str,
        knn_metric_params: dict,
    ) -> None:
        super().__init__(confidence_alpha, knn_k, knn_metric, knn_metric_params)
        self.paired_k_splits = paired_k_splits

    def compute(
        self, train_set: Dict[str, np.ndarray], test_set: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        This function evaluates the actual paired t-test for error difference between two
        classifiers.

        Arguments:
        - 'train_set' - Dictionary with data intended for training of the classifiers.
                        Values with keys 'data_nb' and 'labels_nb' are intended for naive
                        bayes, whereas 'data_knn' and 'labels_knn' are for K nearest
                        neighbours.
        - 'test_set' - Dictionary with data intended for testing of the classifiers:
                       'data', 'labels'.

        Returns:
        - Dictionary of variables computed through the hypothesis test with the following
          values:
          - 'SE' - Standard error of the error differences (Marked as SE in the formulae).
          - 'CRIT_VALUE' - Critical value of the student distribution for
                           'self.confidence_alpha'.
          - 'DIFF_MEAN' - The mean difference of errors between NB and KNN.
          - 'HALF_INTERVAL' - Half of the true error confidence interval (the +- part of
                              the formulae)
          - 'REJECT_H0' - (bool) Whether we can reject the hypothesis H0 that
                          the classifiers have the same error rate.
        """
        # TODO: Implement the computation of the paired t-test (presentation
        # MLCV_5_new.pdf, slides 33, 34).
        # - Train 'GaussianNB' and 'KNeighborsClassifier' using data given in 'train_set'.
        #   - Our zero hypothesis H0 is that these classifiers are equally good, i.e.
        #     the difference in their error is 0.
        # - The error of the classifiers should be computed from their performance on
        #   the 'test_set'.
        # - Use 't.ppf' to get the critical value of the student's t-distribution.
        # - Return a dictionary of the values specified above. The expected return
        #   structure is written for you.
        #
        # - Equally split the test data for testing by 'np.split' into
        #   'self.paired_k_splits' groups.
        nb = GaussianNB()
        knn = KNeighborsClassifier(
            self.knn_k, metric=self.knn_metric, metric_params=self.knn_metric_params
        )

        nb_fitted = nb.fit(train_set["data_nb"], train_set["labels_nb"])
        knn_fitted = knn.fit(train_set["data_knn"], train_set["labels_knn"])

        self.splits = np.split(test_set["data"], self.paired_k_splits)
        self.label_splits = np.split(test_set["labels"], self.paired_k_splits)

        error_diffs = []
        for split, labels in zip(self.splits, self.label_splits):
            err_nb = 1 - nb_fitted.score(split, labels)
            err_knn = 1 - knn_fitted.score(split, labels)
            error_diffs.append(err_nb - err_knn)

        error_diffs = np.array(error_diffs)
        error = (error_diffs - np.mean(error_diffs)) ** 2

        se = np.sqrt(
            (np.sum(error)) / (self.paired_k_splits * (self.paired_k_splits - 1))
        )
        crit_value = t.ppf(1 - self.confidence_alpha / 2, self.paired_k_splits - 1)
        diff_mean = np.mean(error_diffs)
        half_interval = crit_value * se
        reject_h0 = abs(diff_mean / se) > crit_value

        return {
            Results.SE: se,
            Results.CRIT_VALUE: crit_value,
            Results.DIFF_MEAN: diff_mean,
            Results.HALF_INTERVAL: half_interval,
            Results.REJECT_H0: reject_h0,
        }


class CorrectedResampledTTest(ErrorTest):
    """
    Class implementing the corrected resampled t-test for error difference between
    classifiers.
    """

    def __init__(
        self,
        corrected_kfold_splits: int,
        confidence_alpha: float,
        knn_k: int,
        knn_metric: str,
        knn_metric_params: dict,
    ) -> None:
        super().__init__(confidence_alpha, knn_k, knn_metric, knn_metric_params)
        self.corrected_kfold_splits = corrected_kfold_splits

    def compute(self, data: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        This function evaluates the actual corrected resampled t-test for error difference
        between two classifiers.

        Arguments:
        - 'data' - Data for training and testing through the cross-validation mechanism.
        - 'labels' - Labels for training and testing through the cross-validation mechanism.

        Returns:
        - Dictionary of variables computed through the hypothesis test with the following
          values:
          - 'SE' - Standard error of the error differences (Marked as SE in the formulae).
          - 'CRIT_VALUE' - Critical value of the student's distribution for
                           'self.confidence_alpha'.
          - 'DIFF_MEAN' - The mean difference of errors between NB and KNN.
          - 'HALF_INTERVAL' - Half of the true error confidence interval (the +- part of
                              the formulae)
          - 'REJECT_H0' - (bool) Whether we can reject the hypothesis H0 that
                          the classifiers have the same error rate.
        """
        # TODO: Implement the computation of the corrected resampled t-test (presentation
        # MLCV_5_new.pdf, slide 35).
        # - Train and test 'GaussianNB' and 'KNeighborsClassifier' using data given in
        #   the arguments. The test requires a cross-validation-like error computation
        #   as described on the slide and in the lecture.
        #   - Define the classifiers in the cross validation scheme as shown in the code
        #     and train them with appropriate data.
        #   - Our zero hypothesis H0 is that these classifiers are equally good, i.e.
        #     the difference in their error is 0.
        # - Use 't.ppf' to get the critical value of the student's t-distribution.
        # - Return a dictionary of the values specified above. The expected return
        #   structure is written for you.
        #
        # - Use 'sklearn.model_selection.KFold' to split the data into K sets. The K is
        #   given by 'self.corrected_kfold_splits'.
        #   - Then, enumeration of 'kfold.split(data)' to get the train and validation
        #     indices.

        # The classifiers have to be redefined in each cross-validation iteration.
        cv = sklearn.model_selection.KFold(n_splits=self.corrected_kfold_splits)

        err_diffs = []

        for train_index, test_index in cv.split(data):
            X_train, X_test = data[train_index], data[test_index]
            y_train, y_test = labels[train_index], labels[test_index]

            nb = GaussianNB()
            knn = KNeighborsClassifier(
                self.knn_k, metric=self.knn_metric, metric_params=self.knn_metric_params
            )

            nb_fitted = nb.fit(X_train, y_train)
            knn_fitted = knn.fit(X_train, y_train)

            err_nb = 1 - nb_fitted.score(X_test, y_test)
            err_knn = 1 - knn_fitted.score(X_test, y_test)
            err_diffs.append(err_nb - err_knn)

        err_diffs = np.array(err_diffs)
        sum_squared_diffs = np.sum((err_diffs - np.mean(err_diffs)) ** 2)

        n_train = len(train_index)
        n_test = len(test_index)

        correction = (1 / self.corrected_kfold_splits) + (n_test / n_train)

        se = np.sqrt(
            (sum_squared_diffs / (self.corrected_kfold_splits - 1)) * correction
        )

        crit_value = t.ppf(
            1 - self.confidence_alpha / 2, self.corrected_kfold_splits - 1
        )
        diff_mean = np.mean(err_diffs)
        half_interval = crit_value * se
        reject_h0 = abs(diff_mean / se) > crit_value

        return {
            Results.SE: se,
            Results.CRIT_VALUE: crit_value,
            Results.DIFF_MEAN: diff_mean,
            Results.HALF_INTERVAL: half_interval,
            Results.REJECT_H0: reject_h0,
        }


class McNemarTest(ErrorTest):
    """Class implementing the McNemar test for error difference between classifiers."""

    def __init__(
        self,
        confidence_alpha: float,
        knn_k: int,
        knn_metric: str,
        knn_metric_params: dict,
    ) -> None:
        super().__init__(confidence_alpha, knn_k, knn_metric, knn_metric_params)

    def compute(
        self, train_set: Dict[str, np.ndarray], test_set: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        This function evaluates the actual McNemar test for error difference between two
        classifiers.

        Arguments:
        - 'train_set' - Dictionary with data intended for training of the classifiers.
                        Values with keys 'data_nb' and 'labels_nb' are intended for naive
                        bayes, whereas 'data_knn' and 'labels_knn' are for K nearest
                        neighbours.
        - 'test_set' - Dictionary with data intended for testing of the classifiers:
                       'data', 'labels'.

        Returns:
        - Dictionary of variables computed through the hypothesis test with the following
          values:
          - 'M' - The M value computed from the contingency matrix.
          - 'CRIT_VALUE' - Critical value of the CHI^2 distribution for
                           'self.confidence_alpha'.
          - 'DENOMINATOR' - The denominator of the formula for 'M'.
          - 'REJECT_H0' - (bool) Whether we can reject the hypothesis H0 that
                          the classifiers have the same error rate.
        """
        # TODO: Implement the computation of the paired t-test (presentation MLCV_5.pdf,
        # slides 36, 37).
        # - Train 'GaussianNB' and 'KNeighborsClassifier' using data given in 'train_set'.
        #   - Our zero hypothesis H0 is that these classifiers are equally good, i.e.
        #     the difference in their error is 0.
        # - The error of the classifiers should be computed from their performance on
        #   the 'test_set'.
        # - Use 'chi2.ppf' to get the critical value of the Chi squared distribution.
        # - Return a dictionary of the values specified above. The expected return
        #   structure is written for you.
        nb = GaussianNB()
        knn = KNeighborsClassifier(
            self.knn_k, metric=self.knn_metric, metric_params=self.knn_metric_params
        )
        nb_fitted = nb.fit(train_set["data_nb"], train_set["labels_nb"])
        knn_fitted = knn.fit(train_set["data_knn"], train_set["labels_knn"])

        contingency_matrix = np.zeros((2, 2), dtype=int)

        nb_predictions = nb_fitted.predict(test_set["data"])
        knn_predictions = knn_fitted.predict(test_set["data"])

        contingency_matrix[0, 0] = np.sum(
            (nb_predictions == test_set["labels"])
            & (knn_predictions == test_set["labels"])
        )
        contingency_matrix[0, 1] = np.sum(
            (nb_predictions == test_set["labels"])
            & (knn_predictions != test_set["labels"])
        )
        contingency_matrix[1, 0] = np.sum(
            (nb_predictions != test_set["labels"])
            & (knn_predictions == test_set["labels"])
        )
        contingency_matrix[1, 1] = np.sum(
            (nb_predictions != test_set["labels"])
            & (knn_predictions != test_set["labels"])
        )

        denominator = contingency_matrix[0, 1] + contingency_matrix[1, 0]

        m = (
            0.0
            if denominator == 0
            else ((abs(contingency_matrix[0, 1] - contingency_matrix[1, 0]) - 1) ** 2)
            / denominator
        )

        crit_value = chi2.ppf(1 - self.confidence_alpha, df=1)
        reject_h0 = m > crit_value

        return {
            Results.M: m,
            Results.CRIT_VALUE: crit_value,
            Results.DENOMINATOR: denominator,
            Results.REJECT_H0: reject_h0,
        }


def main(args: argparse.Namespace) -> None:
    # NOTE: Your solution will be evaluated exclusively through the 'evaluator.py' script,
    # however, if it is easier for you to run experiments within this script then you can
    # edit this function to do so.
    raise NotImplementedError()


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
