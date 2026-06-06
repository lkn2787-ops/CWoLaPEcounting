#!/usr/bin/env python3
"""Evaluate a trained CWoLa binary classifier on test data.

Produces:
- Prediction probability histogram
- Histogram split by true label
- Normalised confusion matrix
- Classification metrics report (accuracy, precision, recall, F1)

Examples
--------
.. code-block:: bash

    python scripts/test_cwola.py \\
        --test_samples data/test_waveforms.txt \\
        --test_labels data/test_labels.txt \\
        --model_weights output/best_model_weights.weights.h5 \\
        --threshold 0.5 \\
        --output_dir ./output/eval/
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np

from cwola.models import build_cnn_classifier
from cwola.data import load_waveforms, load_labels, preprocess_test_data
from cwola.evaluation import compute_metrics, threshold_predictions
from cwola.visualization import (
    plot_prediction_histogram,
    plot_predictions_by_label,
    plot_confusion_matrix,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CWoLa binary classifier."
    )
    parser.add_argument("--test_samples", type=str, required=True,
                        help="Path to test waveform file.")
    parser.add_argument("--test_labels", type=str, required=True,
                        help="Path to test charge label file.")
    parser.add_argument("--model_weights", type=str, required=True,
                        help="Path to model weights (.weights.h5).")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Classification threshold (default: 0.5).")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size for prediction (default: 128).")
    parser.add_argument("--output_dir", type=str, default="./output/eval",
                        help="Output directory for plots and metrics.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # --- Load data ---
    print("Loading test data ...")
    waveforms = load_waveforms(args.test_samples)
    charges = load_labels(args.test_labels)
    test_x, y_true = preprocess_test_data(waveforms, charges)
    print(f"Test samples: {test_x.shape[0]}")

    # --- Build model & load weights ---
    model = build_cnn_classifier(
        input_shape=(test_x.shape[1], test_x.shape[2]),
        num_classes=2,
    )
    model.load_weights(args.model_weights)
    print("Model weights loaded.")

    # --- Predict ---
    probabilities = model.predict(test_x, batch_size=args.batch_size)
    y_pred = threshold_predictions(probabilities, threshold=args.threshold)

    # --- Save predictions ---
    np.savetxt(
        os.path.join(args.output_dir, "test_predictions.txt"),
        probabilities, fmt="%.6f",
    )

    # --- Plots ---
    plot_prediction_histogram(
        probabilities,
        save_path=os.path.join(args.output_dir, "test_prob_noise_hist.png"),
        log=True, bins=200,
    )
    plot_predictions_by_label(
        probabilities, y_true,
        save_path=os.path.join(args.output_dir, "pred_by_true_label.png"),
        bins=200, log=True,
    )
    plot_confusion_matrix(
        y_true, y_pred,
        class_names=["Noise", "Signal"],
        save_path=os.path.join(args.output_dir, "confusion_matrix_percent.png"),
    )

    # --- Metrics ---
    metrics = compute_metrics(
        y_true, y_pred,
        class_names=("Noise", "Signal"),
        output_file=os.path.join(args.output_dir, "classification_metrics.txt"),
    )
    print("\nClassification Metrics:")
    for key, val in metrics.items():
        print(f"  {key}: {val:.4f}")

    from sklearn.metrics import classification_report
    print("\n" + classification_report(y_true, y_pred, target_names=["Noise", "Signal"]))

    print(f"\nAll outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
