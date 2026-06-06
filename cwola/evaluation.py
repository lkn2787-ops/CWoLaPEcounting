"""Evaluation metrics, confusion matrix, and cascade inference engine.

This module provides:

- Binary classification metrics (accuracy, precision, recall, F1).
- The ``CascadeInference`` class that chains 10 binary CWoLa classifiers
  to perform multi-photoelectron counting without ground-truth labels.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ---------------------------------------------------------------------------
# Binary classification metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_label: int = 1,
    class_names: Optional[Tuple[str, str]] = None,
    output_file: Optional[str] = None,
) -> Dict[str, float]:
    """Compute binary classification performance metrics.

    Parameters
    ----------
    y_true:
        Ground-truth labels.
    y_pred:
        Predicted labels.
    pos_label:
        Which label is considered the "positive" class.
    class_names:
        Optional ``(negative_name, positive_name)`` for report headers.
    output_file:
        If provided, write metrics to this text file.

    Returns
    -------
    dict
        Keys: ``accuracy``, ``noise_accuracy``, ``signal_accuracy``,
        ``precision``, ``recall``, ``f1_score``.
    """
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()

    noise_acc = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    signal_acc = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "noise_accuracy": float(noise_acc),
        "signal_accuracy": float(signal_acc),
        "precision": float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
    }

    if output_file:
        neg_name = class_names[0] if class_names else "Noise"
        pos_name = class_names[1] if class_names else "Signal"
        with open(output_file, "w") as f:
            f.write("Classification Metrics\n")
            f.write("======================\n\n")
            f.write(f"Overall Accuracy:  {metrics['accuracy']:.4f}\n")
            f.write(f"{neg_name} Accuracy:   {metrics['noise_accuracy']:.4f}\n")
            f.write(f"{pos_name} Accuracy:  {metrics['signal_accuracy']:.4f}\n")
            f.write(f"Precision ({pos_name}): {metrics['precision']:.4f}\n")
            f.write(f"Recall ({pos_name}):    {metrics['recall']:.4f}\n")
            f.write(f"F1 Score:          {metrics['f1_score']:.4f}\n")
            f.write(f"\nConfusion Matrix:\n")
            f.write(f"  TN={TN:8d}  FP={FP:8d}\n")
            f.write(f"  FN={FN:8d}  TP={TP:8d}\n")

    return metrics


def threshold_predictions(
    probabilities: np.ndarray,
    threshold: float = 0.5,
    noise_column: int = 1,
) -> np.ndarray:
    """Convert softmax probabilities to hard binary labels via thresholding.

    The convention is: if the probability of the *noise* class exceeds
    ``threshold``, the sample is labelled 0 (noise); otherwise 1 (signal).

    Parameters
    ----------
    probabilities:
        2D array of shape ``(n_samples, n_classes)``.
    threshold:
        Decision threshold on the noise-class probability.
    noise_column:
        Column index in ``probabilities`` corresponding to the noise class.

    Returns
    -------
    np.ndarray
        1D integer array of predicted labels (0 or 1).
    """
    prob_noise = probabilities[:, noise_column]
    return (prob_noise < threshold).astype(int)


# ---------------------------------------------------------------------------
# Cascade inference engine
# ---------------------------------------------------------------------------

class CascadeInference:
    """Cascade binary classifier chain for multi-photoelectron counting.

    The cascade uses 10 independently trained CWoLa binary classifiers,
    each specialised in distinguishing *k*-PE events from *≥(k+1)*-PE events.
    Inference proceeds sequentially:

    1. All waveforms pass through the *0PE vs ≥1PE* model.
       Those classified as *0PE* are assigned class 0.
    2. Remaining waveforms pass through *1PE vs ≥2PE*, and so on.
    3. Waveforms surviving all 10 stages are assigned class 10 (≥10 PE).

    Parameters
    ----------
    model_paths:
        List of 10 paths to ``.weights.h5`` files, ordered from k=0 to k=9.
    thresholds:
        List of 10 classification thresholds (one per model).
    input_shape:
        Model input shape, default ``(1000, 1)``.
    filter_config:
        CNN filter configuration (must match the saved weights).
    """

    def __init__(
        self,
        model_paths: List[str],
        thresholds: List[float],
        input_shape: Tuple[int, int] = (1000, 1),
        filter_config: Optional[Dict[str, int]] = None,
    ) -> None:
        if len(model_paths) != 10:
            raise ValueError(f"Expected 10 model paths, got {len(model_paths)}")
        if len(thresholds) != 10:
            raise ValueError(f"Expected 10 thresholds, got {len(thresholds)}")

        self.model_paths = model_paths
        self.thresholds = thresholds
        self.input_shape = input_shape

        if filter_config is None:
            filter_config = {
                "cnn_l1": 32, "cnn_l2": 64, "cnn_l3": 64,
                "cnn_l4": 128, "cnn_l5": 256, "cnn_l6": 256,
            }
        self.filter_config = filter_config

        # Load the shared model architecture once
        from .models import build_cnn_classifier
        self._model = build_cnn_classifier(
            input_shape=input_shape,
            filter_config=filter_config,
            num_classes=2,
        )

    def predict(
        self,
        waveforms: np.ndarray,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Run cascade inference and return predicted PE class (0–10).

        Parameters
        ----------
        waveforms:
            2D array of shape ``(n_samples, 1000)`` or 3D ``(n_samples, 1000, 1)``.
        batch_size:
            Batch size for model prediction.

        Returns
        -------
        np.ndarray
            1D integer array of predicted PE class.  Values range from 0 to 10,
            where 10 represents ≥10 PE.
        """
        n_samples = waveforms.shape[0]
        if waveforms.ndim == 2:
            waveforms = waveforms.reshape(-1, *self.input_shape)

        pred_class = -np.ones(n_samples, dtype=int)
        current_indices = np.arange(n_samples)
        current_waveforms = waveforms

        for k, (weight_path, thresh) in enumerate(
            zip(self.model_paths, self.thresholds)
        ):
            self._model.load_weights(weight_path)
            probs = self._model.predict(current_waveforms, batch_size=batch_size, verbose=0)
            signal_prob = probs[:, 1]

            # Predict noise (0) if signal prob < threshold
            pred_binary = (signal_prob < thresh).astype(int)

            noise_mask = pred_binary == 0
            noise_global_indices = current_indices[noise_mask]
            pred_class[noise_global_indices] = k

            signal_indices = current_indices[~noise_mask]
            current_indices = signal_indices
            current_waveforms = waveforms[current_indices]

            print(
                f"  Model {k + 1} ({k}PE vs ≥{k+1}PE): "
                f"noise={len(noise_global_indices)}, remaining={len(current_indices)}"
            )

            if len(current_indices) == 0:
                print(f"  All samples classified by stage {k + 1}.")
                break

        # Remaining samples → class 10 (≥10 PE)
        if len(current_indices) > 0:
            pred_class[current_indices] = 10
            print(f"  {len(current_indices)} samples classified as ≥10PE.")

        assert np.all(pred_class >= 0), "Some samples were not classified!"
        return pred_class

    def evaluate(
        self,
        waveforms: np.ndarray,
        true_pe: np.ndarray,
        batch_size: int = 128,
        output_dir: Optional[str] = None,
    ) -> Dict[str, float]:
        """Run cascade inference and compute 11-class evaluation metrics.

        Parameters
        ----------
        waveforms:
            Waveform data (2D or 3D).
        true_pe:
            1D integer array of ground-truth PE counts.
        batch_size:
            Batch size for prediction.
        output_dir:
            If provided, save predicted classes and confusion matrix here.

        Returns
        -------
        dict
            Multi-class accuracy and per-class accuracy breakdown.
        """
        pred_class = self.predict(waveforms, batch_size=batch_size)
        true_class = np.where(true_pe >= 10, 10, true_pe.astype(int))

        accuracy = float(accuracy_score(true_class, pred_class))

        cm = confusion_matrix(true_class, pred_class, labels=range(11))

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            np.savetxt(
                os.path.join(output_dir, "predicted_pe.txt"), pred_class, fmt="%d"
            )
            np.savetxt(
                os.path.join(output_dir, "confusion_matrix_counts.txt"), cm, fmt="%d"
            )

        return {
            "accuracy": accuracy,
            "confusion_matrix": cm,
        }
