
from typing import List
import numpy as np
import matplotlib.pyplot as plt

def set_axes(axes : plt.Axes, title : str, x_label : str, y_label : str) -> None:
    """
    Sets basic properties of pyplot Axes object. The functions sets axes labels, title and
    displays the legend of the figure.

    Arguments:
    - 'axes' - Pyplot Axes object to edit.
    - 'title' - The new title of the Axes object.
    - 'x_label' - The new label of the X axis.
    - 'y_label' - The new label of the Y axis.
    """
    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.legend()

def draw_ap_plot(
        axes : plt.Axes,
        precisions : np.ndarray,
        ap_precisions : np.ndarray,
        recalls : np.ndarray,
        ap_value : float,
        ap_name : str
    ) -> None:
    """
    Draws an average precision curve together with the precision recall curve in the same
    pyplot Axes object. Name and a floating point value can be specified, which will be written
    in the title of the Axes object.

    Arguments:
    - 'axes' - Pyplot Axes object for drawing.
    - 'precisions' - Precision values for the plot.
    - 'ap_precisions' - Average precision values to draw (approximated/interpolated).
    - 'recalls' - Recall values for the plot.
    - 'ap_value' - Float value, which will be written in the title.
    - 'ap_name' - String name, which will be written in the title together with 'ap_value'.
    """
    axes.step(recalls, ap_precisions, where='post', label="AP")
    axes.plot(recalls, precisions, label="PR")
    axes.set_title("{}: {:.6f}".format(ap_name, ap_value))
    axes.set_xlabel("Recall")
    axes.set_ylabel("Precision")
    axes.legend()

def visualize_metric_arrays(
        sets : List[np.ndarray], names : List[str], thresholds : np.ndarray
    ) -> None:
    """
    This function visualises arrays of metric values for multiple classifiers in plots,
    one for each metric comparing the performance of all classifiers.

    Arguments:
    - 'sets' - List of arrays, where each array contains values of one metric for all
               classifiers.
    - 'names' - Names of the metrics shown as plot titles.
    - 'thresholds' - The thresholds at which the metric values were computed.
    """
    fig, ax = plt.subplots(1, len(sets), figsize=(16, 4))
    for i in range(len(sets)):
        ax_i : plt.Axes = ax[i]
        ax_i.set_title(names[i])
        for j in range(5):
            ax_i.plot(thresholds, sets[i][j], label="Classifier {}".format(j))
        ax_i.set_xlabel("Threshold")
        ax_i.set_ylabel("{}".format(names[i]))
        ax_i.legend()
    fig.tight_layout()
    plt.show()
