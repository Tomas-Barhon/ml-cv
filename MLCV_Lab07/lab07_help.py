
from typing import List, Sequence, Tuple, Union
from pathlib import Path
import numpy as np

def load_string_data(filename : Union[Path, str]) -> List[List[str]]:
    """
    Loads table-like text file, where items in rows are separated with comma, into a list
    of lists, preserving the string items.

    Arguments:
    - 'filename' - Path to the table-like file.

    Returns:
    - List of lists of strings with items fromt the table.
    """
    with open(filename) as f:
        lines = f.readlines()
        data = [line.split(",") for line in lines]
    return data

def string_categories_to_int(
        string_data : Sequence[Sequence[str]]
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Converts categorical data given in a table of strings into numerical data, where each
    string value is replaced by a corresponding number. The numbers are ordered in
    the ascending order as returned by 'np.unique'.

    Arguments:
    - 'string_data' - List of lists (or equivalent structure) with string values
                      corresponding to categories.

    Returns:
    - NDArray with string values replaced by corresponding numbers.
    - List of string values, where the string on index 'i' represents the name of
      the category with value 'i'.
    """
    string_data = np.asarray(string_data)
    unique_lines = []
    value_names = []
    for i in range(string_data.shape[1]):
        values, indices = np.unique(string_data[:, i], return_inverse=True)
        unique_lines.append(indices)
        value_names.append(values)
    data = np.vstack(unique_lines).T
    
    return data, value_names

def load_shrooms(filename : Union[Path, str]) -> Tuple[np.ndarray, List[np.ndarray], List[str]]:
    """
    Loads data for classification of mushrooms into edible and poisonous. The file is
    expected to have string names of the categories as feature values and this function
    translates this type of data into numerical feature values with indices corresponding
    to names.

    Arguments:
    - 'filename' - Path to the mushroom data file.

    Returns:
    - Mushroom feature data with names replaced by numbers.
    - Names of the categories ordered such that name on index 'i' corresponds to feature
      value 'i'.
    - Names of the features (columns).
    """
    string_data = load_string_data(filename)
    data, names = string_categories_to_int(string_data)
    feature_names = [
        "Cap shape", "Cap surface", "Cap color", "Has bruises", "Odor", "Gill attachment",
        "Gill spacing", "Gill size", "Gill color", "Stalk shape", "Stalk root",
        "Stalk surf. above ring", "Stalk surf. below ring", "Stalk col. above ring",
        "Stalk col. below ring", "Veil type", "Veil color", "Ring number", "Ring type",
        "Spore print color", "Population", "Habitat"
    ]
    return data, names, feature_names

def label_summary(
        predictions : np.ndarray, labels : np.ndarray, names : Sequence[np.ndarray]
    ) -> None:
    """
    Prints the label summary of classification success for the mushroom dataset.

    Arguments:
    - 'predictions' - Classifier predictions.
    - 'labels' - True labels.
    - 'names' - Value names of the classes/features.
    """
    misclassified = predictions != labels
    err = np.mean(misclassified)
    print(f"Misclassification error (Error rate): {err:.4f}")
    # NOTE: 'names[0]' are the class names: EDIBLE, POISONOUS.
    classes, counts = np.unique(names[0][labels[misclassified]], return_counts=True)
    for cls, count in zip(classes, counts):
        print(f"The class \"{cls}\" was misclassified {count} times.")

def generate_data(
        generator : np.random.RandomState,
        count : int,
        mus : Sequence[Sequence[float]],
        sigmas : Sequence[np.ndarray],
        label_multipliers : Sequence[int]
    ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates multivariate normal dataset with given centres, covariance matrices and
    labels.

    Arguments:
    - 'generator' - Random number generator used for reproducibility.
    - 'count' - Number of points in each class.
    - 'mus' - The centre points of all gaussians.
    - 'sigmas' - Covariance matrices of all the gaussians.
    - 'label_multipliers' - Requested label numbers for all classes.

    Returns:
    - Generated data matrix.
    - Generated label array.
    """
    if len(mus) != len(sigmas):
        raise ValueError(
            "Data generation received different number of means than covariance matrices!"
        )
    data = []
    labels = []
    for mu, sigma, labelMul in zip(mus, sigmas, label_multipliers):
        data.append(generator.multivariate_normal(mu, sigma, size=count))
        labels.append(np.ones([count]) * labelMul)
    
    return np.vstack(data), np.hstack(labels)
