#!/usr/bin/env python3
"""Run cascade multi-PE photon counting inference.

Loads 10 pre-trained CWoLa binary classifiers (0PE vs ≥1PE through
9PE vs ≥10PE) and chains them sequentially to classify every input
waveform into one of 11 PE classes (0–10, where 10 = ≥10 PE).

Examples
--------
.. code-block:: bash

    # Run cascade with explicit model paths
    python scripts/run_cascade.py \\
        --test_samples data/test_waveforms.txt \\
        --test_labels data/test_labels.txt \\
        --model_dir ./output/cascade_models/ \\
        --thresholds 0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5 \\
        --output_dir ./output/cascade_eval/

    # Use a single threshold for all 10 models
    python scripts/run_cascade.py \\
        --test_samples data/test_waveforms.txt \\
        --test_labels data/test_labels.txt \\
        --model_dir ./output/cascade/ \\
        --thresholds 0.5 \\
        --output_dir ./output/cascade_eval/
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np

from cwola.evaluation import CascadeInference
from cwola.data import load_waveforms, load_raw_label_lines, get_true_pe
from cwola.visualization import plot_confusion_matrix


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cascade multi-PE photon counting inference."
    )
    parser.add_argument("--test_samples", type=str, required=True,
                        help="Path to test waveform file.")
    parser.add_argument("--test_labels", type=str, required=True,
                        help="Path to test charge label file.")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Directory containing model weights. "
                             "Expected files: model_0PE.weights.h5, model_1PE.weights.h5, ...")
    parser.add_argument("--thresholds", type=str, required=True,
                        help="Comma-separated thresholds, or a single value "
                             "applied to all 10 models.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="./output/cascade_eval")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Parse thresholds
    threshold_strs = args.thresholds.split(",")
    if len(threshold_strs) == 1:
        thresholds = [float(threshold_strs[0])] * 10
    elif len(threshold_strs) == 10:
        thresholds = list(map(float, threshold_strs))
    else:
        raise ValueError("--thresholds must be either 1 or 10 values")

    # Assemble model paths
    model_paths = [
        os.path.join(args.model_dir, f"model_{k}PE.weights.h5")
        for k in range(10)
    ]
    for i, p in enumerate(model_paths):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Model {i} weight file not found: {p}")

    # Load data
    print("Loading test data ...")
    waveforms = load_waveforms(args.test_samples)
    raw_labels = load_raw_label_lines(args.test_labels)
    true_pe = get_true_pe(raw_labels)
    print(f"Loaded {waveforms.shape[0]} waveforms.")

    # Run cascade
    cascade = CascadeInference(
        model_paths=model_paths,
        thresholds=thresholds,
    )

    print("\nRunning cascade inference ...")
    pred_class = cascade.predict(waveforms, batch_size=args.batch_size)

    # Map true PE to classes
    true_class = np.where(true_pe >= 10, 10, true_pe.astype(int))

    class_names = [f"{i}PE" for i in range(10)] + ["≥10PE"]

    # Confusion matrix
    cm = plot_confusion_matrix(
        true_class, pred_class,
        class_names=class_names,
        normalize=True,
        title="Cascade Confusion Matrix",
        save_path=os.path.join(args.output_dir, "confusion_matrix_multiclass.png"),
    )

    # Save
    np.savetxt(os.path.join(args.output_dir, "predicted_pe.txt"), pred_class, fmt="%d")
    np.savetxt(os.path.join(args.output_dir, "confusion_matrix_counts.txt"), cm, fmt="%d")

    # Per-class accuracy
    row_sums = cm.sum(axis=1)
    diag = np.diag(cm)
    per_class_acc = diag / np.where(row_sums > 0, row_sums, 1)

    print("\nPer-class accuracy:")
    for i, acc in enumerate(per_class_acc):
        name = class_names[i]
        print(f"  {name:>8s}: {acc:.4f}  ({diag[i]}/{row_sums[i]})")

    overall = diag.sum() / row_sums.sum()
    print(f"\nOverall accuracy: {overall:.4f}")
    print(f"Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
