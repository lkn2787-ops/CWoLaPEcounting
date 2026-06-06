#!/usr/bin/env python3
"""End-to-end quickstart example for CWoLaWaveRec.

This script demonstrates the full CWoLa waveform photon counting pipeline
in ~100 lines, from data generation through training to cascade inference.

.. code-block:: bash

    python examples/quickstart.py
"""

import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cwola.waveform import (
    generate_spe_template,
    generate_mc_dataset,
    save_waveforms,
)
from cwola.models import build_cnn_classifier
from cwola.data import load_waveforms, load_labels, split_train_val, preprocess_test_data
from cwola.training import build_optimizer, create_callbacks
from cwola.evaluation import compute_metrics, threshold_predictions


def run_demo() -> None:
    """Run a mini CWoLa pipeline demo."""

    # Create a temporary working directory
    work_dir = tempfile.mkdtemp(prefix="cwola_demo_")
    print(f"Working directory: {work_dir}")

    # ------------------------------------------------------------------
    # Step 0: Set up small-scale parameters
    # ------------------------------------------------------------------
    N_TRAIN_SIGNAL = 500
    N_TRAIN_NOISE = 500
    N_TEST = 200
    WAVEFORM_LENGTH = 1000
    EPOCHS = 5          # Small number for demo
    BATCH_SIZE = 64

    # ------------------------------------------------------------------
    # Step 1: Generate SPE template
    # ------------------------------------------------------------------
    print("\n[1/6] Generating SPE template ...")
    spe_template, _ = generate_spe_template(spe_length=200, dt=1.0, align=False)

    # Create a simple uniform fluorescence distribution for demo
    fluorescence_dist = np.ones(WAVEFORM_LENGTH) / WAVEFORM_LENGTH

    # ------------------------------------------------------------------
    # Step 2: Generate training data (signal & noise)
    # ------------------------------------------------------------------
    print("\n[2/6] Generating training data ...")
    noise_std = 3.0

    # Generate signal-enriched data (higher PE counts)
    signal_waveforms, _, signal_pe, _ = generate_mc_dataset(
        spe_template, noise_std, fluorescence_dist,
        num_waveforms=N_TRAIN_SIGNAL, waveform_length=WAVEFORM_LENGTH,
        seed=42,
    )
    print(f"  Signal dataset: {signal_waveforms.shape}, mean PE = {signal_pe.mean():.1f}")

    # Generate noise-only data (set both Poisson means to 0)
    noise_waveforms = np.random.normal(0, noise_std, (N_TRAIN_NOISE, WAVEFORM_LENGTH))
    print(f"  Noise dataset:  {noise_waveforms.shape}")

    # Save training files
    signal_file = os.path.join(work_dir, "signal_train.txt")
    noise_file = os.path.join(work_dir, "noise_train.txt")
    save_waveforms(signal_waveforms, signal_file)
    save_waveforms(noise_waveforms, noise_file)

    # ------------------------------------------------------------------
    # Step 3: Train a CWoLa binary classifier
    # ------------------------------------------------------------------
    print("\n[3/6] Training CWoLa binary classifier ...")
    train_x, train_y, val_x, val_y, _, _ = split_train_val(
        load_waveforms(signal_file), load_waveforms(noise_file),
        val_split=0.1,
    )

    model = build_cnn_classifier(
        input_shape=(WAVEFORM_LENGTH, 1),
        num_classes=2,
    )
    model.compile(
        loss="categorical_crossentropy",
        optimizer=build_optimizer(schedule="cosine", initial_lr=0.02, decay_steps=50000),
        metrics=["accuracy"],
    )

    ckpt_dir = os.path.join(work_dir, "checkpoints")
    callbacks = create_callbacks(output_dir=ckpt_dir, save_every_epoch=False)

    model.fit(
        train_x, train_y,
        batch_size=BATCH_SIZE, epochs=EPOCHS,
        validation_data=(val_x, val_y),
        callbacks=callbacks, verbose=1,
    )
    print("  Training complete.")

    # ------------------------------------------------------------------
    # Step 4: Evaluate on test data
    # ------------------------------------------------------------------
    print("\n[4/6] Evaluating on test data ...")

    # Generate mixed test data (signal + noise)
    test_signal, _, test_signal_pe, _ = generate_mc_dataset(
        spe_template, noise_std, fluorescence_dist,
        num_waveforms=N_TEST // 2, waveform_length=WAVEFORM_LENGTH,
        seed=123,
    )
    test_noise = np.random.normal(0, noise_std, (N_TEST // 2, WAVEFORM_LENGTH))
    test_waveforms = np.concatenate([test_signal, test_noise], axis=0)
    test_charges = np.concatenate([
        test_signal_pe.astype(np.float32),
        np.zeros(N_TEST // 2, dtype=np.float32),
    ])

    test_x, y_true = preprocess_test_data(test_waveforms, test_charges)

    weights_path = os.path.join(ckpt_dir, "best_model_weights.weights.h5")
    model.load_weights(weights_path)

    probabilities = model.predict(test_x, batch_size=BATCH_SIZE)
    y_pred = threshold_predictions(probabilities, threshold=0.5)

    # ------------------------------------------------------------------
    # Step 5: Report metrics
    # ------------------------------------------------------------------
    print("\n[5/6] Results:")
    print("=" * 50)
    metrics = compute_metrics(y_true, y_pred, class_names=("Noise", "Signal"))
    for key, val in metrics.items():
        print(f"  {key:>20s}: {val:.4f}")

    # ------------------------------------------------------------------
    # Step 6: Clean up
    # ------------------------------------------------------------------
    print(f"\n[6/6] Demo complete. Output in: {work_dir}")
    print("Run with larger N_TRAIN_* and EPOCHS for real experiments.")


if __name__ == "__main__":
    run_demo()
