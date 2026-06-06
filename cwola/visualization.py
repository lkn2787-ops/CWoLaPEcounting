"""Visualization utilities for waveform analysis and model evaluation.

All plotting functions accept an optional ``save_path`` parameter.
When provided the figure is saved to disk and closed; otherwise it is
displayed interactively via ``plt.show()``.
"""

import os
from typing import List, Optional, Sequence, Union

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------------
# Waveform plots
# ---------------------------------------------------------------------------

def plot_waveforms(
    waveforms: np.ndarray,
    labels: Optional[np.ndarray] = None,
    n_examples: int = 4,
    title: str = "Waveform Examples",
    save_path: Optional[str] = None,
) -> None:
    """Plot a few example waveforms, optionally with PE hit markers.

    Parameters
    ----------
    waveforms:
        2D array of shape ``(n_samples, n_timepoints)``.
    labels:
        Optional 1D label array (same shape as waveform) with hit-time markers.
    n_examples:
        Number of examples to show.
    title:
        Figure title.
    save_path:
        If provided, save figure to this path.
    """
    n_examples = min(n_examples, waveforms.shape[0])
    fig, axes = plt.subplots(2, (n_examples + 1) // 2, figsize=(12, 8))
    axes = np.atleast_1d(axes).flatten()

    for i in range(n_examples):
        ax = axes[i]
        ax.plot(waveforms[i], "b-", label="Waveform")
        if labels is not None and labels.ndim == 2:
            hit_indices = np.where(labels[i] != 0)[0]
            for idx in hit_indices:
                ax.axvline(idx, color="r", linestyle="--", alpha=0.7)
        ax.set_xlabel("Time [ns]")
        ax.set_ylabel("Amplitude")
        ax.set_title(f"Example {i + 1}")
        ax.legend(fontsize="small")
    fig.suptitle(title)
    fig.tight_layout()
    _save_or_show(save_path)


def plot_average_waveform(
    signal: np.ndarray,
    noise: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """Plot average signal vs average noise waveform side-by-side.

    Parameters
    ----------
    signal:
        2D array of signal waveforms.
    noise:
        2D array of noise waveforms.
    save_path:
        Optional save path.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

    ax1.plot(np.mean(signal, axis=0), label="Signal")
    ax1.set_title("Average Waveform (Signal)")
    ax1.set_xlabel("Time [ns]")
    ax1.set_ylabel("Amplitude")
    ax1.legend()

    ax2.plot(np.mean(noise, axis=0), label="Noise")
    ax2.set_title("Average Waveform (Noise)")
    ax2.set_xlabel("Time [ns]")
    ax2.set_ylabel("Amplitude")
    ax2.legend()

    fig.tight_layout()
    _save_or_show(save_path)


# ---------------------------------------------------------------------------
# Prediction visualisation
# ---------------------------------------------------------------------------

def plot_prediction_histogram(
    probabilities: np.ndarray,
    noise_column: int = 1,
    bins: int = 200,
    log: bool = True,
    save_path: Optional[str] = None,
) -> None:
    """Histogram of model prediction probabilities.

    Parameters
    ----------
    probabilities:
        2D array of softmax outputs, shape ``(n, n_classes)``.
    noise_column:
        Index of the noise-class probability.
    bins:
        Number of histogram bins.
    log:
        Use log scale for the y-axis.
    save_path:
        Optional save path.
    """
    prob_noise = probabilities[:, noise_column]

    plt.figure(figsize=(8, 6))
    plt.hist(prob_noise, bins=bins, edgecolor="black", histtype="step", alpha=1.0)
    plt.yscale("log" if log else "linear")
    plt.xlabel("Probability (Noise)")
    plt.ylabel("Count" + (" (log scale)" if log else ""))
    plt.title("Histogram of Noise Probability")
    plt.tight_layout()
    _save_or_show(save_path)


def plot_predictions_by_label(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    noise_column: int = 1,
    bins: int = 200,
    log: bool = True,
    noise_label: str = "Noise",
    signal_label: str = "Signal",
    save_path: Optional[str] = None,
) -> None:
    """Prediction histogram split by ground-truth label.

    Parameters
    ----------
    probabilities:
        Model softmax outputs.
    y_true:
        Binary ground-truth labels (0 = noise, 1 = signal).
    noise_column:
        Column index for noise probability.
    bins:
        Number of histogram bins.
    log:
        Use log y-scale.
    noise_label, signal_label:
        Legend labels.
    save_path:
        Optional save path.
    """
    prob_noise = probabilities[:, noise_column]
    bin_edges = np.linspace(0, 1, bins + 1)

    plt.figure(figsize=(8, 6))
    plt.hist(
        prob_noise[y_true == 1], bins=bin_edges,
        histtype="step", alpha=0.7, log=log,
        label=signal_label, color="blue",
    )
    plt.hist(
        prob_noise[y_true == 0], bins=bin_edges,
        histtype="step", alpha=0.3, log=log,
        label=noise_label, color="red",
    )
    plt.xlabel("Probability (Noise)")
    plt.ylabel("Count" + (" (log scale)" if log else ""))
    plt.title("Prediction Distribution by True Label")
    plt.legend()
    plt.tight_layout()
    _save_or_show(save_path)


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
    normalize: bool = True,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
) -> np.ndarray:
    """Plot a (optionally normalised) confusion matrix as a heatmap.

    Parameters
    ----------
    y_true, y_pred:
        Ground-truth and predicted labels.
    class_names:
        Tick labels.  Auto-generated from unique labels if not given.
    normalize:
        If True, show row percentages; otherwise raw counts.
    title:
        Figure title.
    save_path:
        Optional save path.

    Returns
    -------
    np.ndarray
        The confusion matrix array (raw counts).
    """
    from sklearn.metrics import confusion_matrix as sk_cm

    labels = np.unique(np.concatenate([y_true, y_pred]))
    cm = sk_cm(y_true, y_pred, labels=labels)

    if normalize:
        display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
        title = f"{title} (%)"
    else:
        display = cm
        fmt = "d"

    if class_names is None:
        class_names = [str(label) for label in labels]

    plt.figure(figsize=(max(6, len(labels) * 0.8), max(5, len(labels) * 0.7)))
    sns.heatmap(
        display, annot=True, fmt=fmt, cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        annot_kws={"size": 10},
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    _save_or_show(save_path)
    return cm


# ---------------------------------------------------------------------------
# Learning curves
# ---------------------------------------------------------------------------

def plot_learning_curves(
    history: Union[dict, "tf.keras.callbacks.History"],
    save_path: Optional[str] = None,
) -> None:
    """Plot training and validation loss/accuracy from a Keras history object.

    Parameters
    ----------
    history:
        A ``History.history`` dictionary or a ``History`` object.
    save_path:
        Optional save path.
    """
    if hasattr(history, "history"):
        history = history.history

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.get("loss", []), label="Train Loss")
    ax1.plot(history.get("val_loss", []), label="Val Loss")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    # Try both "accuracy" and "acc"
    acc_key = "accuracy" if "accuracy" in history else "acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in history else "val_acc"
    ax2.plot(history.get(acc_key, []), label="Train Acc")
    ax2.plot(history.get(val_acc_key, []), label="Val Acc")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True)

    fig.tight_layout()
    _save_or_show(save_path)


# ---------------------------------------------------------------------------
# Charge distribution
# ---------------------------------------------------------------------------

def plot_charge_distribution(
    waveforms: np.ndarray,
    xlim: Tuple[float, float] = (0, 1000),
    bins: int = 1000,
    log: bool = True,
    save_path: Optional[str] = None,
) -> None:
    """Plot the charge histogram of a waveform dataset.

    Charge is computed as the sum of all samples in each waveform.

    Parameters
    ----------
    waveforms:
        2D waveform array.
    xlim:
        X-axis limits.
    bins:
        Number of histogram bins.
    log:
        Use log y-scale.
    save_path:
        Optional save path.
    """
    charge = waveforms.sum(axis=1)

    plt.figure(figsize=(8, 6))
    plt.hist(charge, bins=bins, edgecolor="black", histtype="step",
             log=log, alpha=1.0)
    plt.xlabel("Electric Charge")
    plt.ylabel("Count" + (" (log scale)" if log else ""))
    plt.title("Waveform Charge Histogram")
    plt.xlim(xlim)
    plt.tight_layout()
    _save_or_show(save_path)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _save_or_show(save_path: Optional[str]) -> None:
    """Save the current figure to ``save_path``, or show it interactively."""
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
