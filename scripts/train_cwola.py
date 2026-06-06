#!/usr/bin/env python3
"""Train a CWoLa binary classifier on signal-enriched vs noise-enriched waveforms.

This script implements the core CWoLa training loop: two mixed sample sets
(signal-enriched and noise-enriched) are loaded, merged, shuffled, and used
to train a 6-layer Conv1D classifier.  The resulting model can distinguish
signal-like waveforms from noise-like waveforms without requiring per-sample
ground-truth labels.

Examples
--------
.. code-block:: bash

    # Basic CWoLa training
    python scripts/train_cwola.py \\
        --signal_file data/signal_waveforms.txt \\
        --noise_file data/noise_waveforms.txt \\
        --epochs 100 --batch_size 128 \\
        --output_dir ./output/cwola_2class/

    # Training with custom filter config
    python scripts/train_cwola.py \\
        --signal_file data/signal.txt --noise_file data/noise.txt \\
        --cnn_l4 256 --cnn_l5 512 --cnn_l6 512 \\
        --epochs 50
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse

from cwola.models import build_cnn_classifier
from cwola.data import load_waveforms, split_train_val
from cwola.training import build_optimizer, create_callbacks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a CWoLa binary waveform classifier."
    )
    # Data
    parser.add_argument("--signal_file", type=str, required=True,
                        help="Path to signal-enriched waveform file.")
    parser.add_argument("--noise_file", type=str, required=True,
                        help="Path to noise-enriched waveform file.")
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Validation fraction (default: 0.1).")

    # Model
    parser.add_argument("--input_length", type=int, default=1000,
                        help="Waveform length (default: 1000).")
    parser.add_argument("--num_classes", type=int, default=2,
                        help="Number of output classes (default: 2).")
    parser.add_argument("--cnn_l1", type=int, default=32)
    parser.add_argument("--cnn_l2", type=int, default=64)
    parser.add_argument("--cnn_l3", type=int, default=64)
    parser.add_argument("--cnn_l4", type=int, default=128)
    parser.add_argument("--cnn_l5", type=int, default=256)
    parser.add_argument("--cnn_l6", type=int, default=256)

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--initial_lr", type=float, default=0.02,
                        help="Initial learning rate (default: 0.02).")
    parser.add_argument("--decay_steps", type=int, default=50000,
                        help="Cosine decay steps (default: 50000).")

    # Output
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Output directory for weights and logs.")
    parser.add_argument("--no_epoch_weights", action="store_true",
                        help="Disable saving weights every epoch.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # --- Load data ---
    print("Loading data ...")
    signal = load_waveforms(args.signal_file)
    noise = load_waveforms(args.noise_file)
    print(f"Signal: {signal.shape}, Noise: {noise.shape}")

    # --- Split ---
    train_x, train_y, val_x, val_y, _, _ = split_train_val(
        signal, noise, val_split=args.val_split,
    )

    # --- Build model ---
    filter_config = {
        "cnn_l1": args.cnn_l1, "cnn_l2": args.cnn_l2, "cnn_l3": args.cnn_l3,
        "cnn_l4": args.cnn_l4, "cnn_l5": args.cnn_l5, "cnn_l6": args.cnn_l6,
    }
    model = build_cnn_classifier(
        input_shape=(args.input_length, 1),
        filter_config=filter_config,
        num_classes=args.num_classes,
    )
    model.summary()

    # --- Compile ---
    optimizer = build_optimizer(
        schedule="cosine",
        initial_lr=args.initial_lr,
        decay_steps=args.decay_steps,
    )
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizer,
        metrics=["accuracy"],
    )

    # --- Callbacks ---
    callbacks = create_callbacks(
        output_dir=args.output_dir,
        save_every_epoch=not args.no_epoch_weights,
    )

    # --- Train ---
    print(f"\nStarting training ({args.epochs} epochs, batch_size={args.batch_size}) ...")
    model.fit(
        train_x, train_y,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(val_x, val_y),
        callbacks=callbacks,
        verbose=1,
    )
    print(f"\nTraining complete. Output saved to {args.output_dir}")


if __name__ == "__main__":
    main()
