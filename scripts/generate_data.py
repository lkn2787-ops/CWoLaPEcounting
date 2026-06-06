#!/usr/bin/env python3
"""Generate simulated PMT waveform datasets using Monte Carlo methods.

This script produces training/validation/test data in the format expected
by the CWoLa training and evaluation pipelines.

Examples
--------
.. code-block:: bash

    # Generate a small test dataset
    python scripts/generate_data.py --n_samples 10000 --output_dir ./data/

    # Full-scale generation
    python scripts/generate_data.py --n_samples 600000 --output_dir ./data/
"""

import os
import sys
import argparse
import numpy as np

# Allow running from the scripts/ directory or the project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cwola.waveform import (
    generate_spe_template,
    compute_baseline_noise,
    apply_bilateral_filter,
    generate_mc_dataset,
    extract_peak_time_distribution,
    normalize_distribution,
    save_waveforms,
)
from cwola.data import load_waveforms


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate simulated PMT waveform datasets."
    )
    parser.add_argument(
        "--n_samples", type=int, default=600000,
        help="Number of waveforms to generate (default: 600000).",
    )
    parser.add_argument(
        "--waveform_length", type=int, default=1000,
        help="Length of each waveform in samples (default: 1000).",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./data",
        help="Output directory (default: ./data).",
    )
    parser.add_argument(
        "--noise_file", type=str, default=None,
        help="Path to a real waveform file for noise estimation. "
             "If not provided, uses a default noise std of 3.0.",
    )
    parser.add_argument(
        "--fluorescence_file", type=str, default=None,
        help="Path to a pre-computed fluorescence distribution (.npy). "
             "If not provided, a uniform distribution is used.",
    )
    parser.add_argument(
        "--amplitude_jitter", type=float, default=0.3,
        help="Gaussian amplitude jitter sigma (default: 0.3).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # --- Step 1: Noise estimation ---
    if args.noise_file and os.path.isfile(args.noise_file):
        print(f"Estimating noise from {args.noise_file} ...")
        real_waveforms = load_waveforms(args.noise_file)
        filtered = apply_bilateral_filter(real_waveforms)
        _, noise_std = compute_baseline_noise(filtered)
    else:
        noise_std = 3.0
        print(f"No noise file provided — using default noise_std = {noise_std}")

    # --- Step 2: Fluorescence distribution ---
    if args.fluorescence_file and os.path.isfile(args.fluorescence_file):
        print(f"Loading fluorescence distribution from {args.fluorescence_file}")
        fluorescence_dist = np.load(args.fluorescence_file)
        fluorescence_dist = fluorescence_dist / fluorescence_dist.sum()
    else:
        print("No fluorescence file — using uniform distribution.")
        fluorescence_dist = np.ones(args.waveform_length) / args.waveform_length

    # --- Step 3: SPE template ---
    print("Generating SPE template ...")
    spe_template, _ = generate_spe_template(
        spe_length=200, dt=1.0, align=False, plot=False,
    )

    # --- Step 4: Monte Carlo generation ---
    print(f"Generating {args.n_samples} waveforms ...")
    waveforms, hit_times, pe_counts, labels_1d = generate_mc_dataset(
        spe_template=spe_template,
        noise_std=noise_std,
        fluorescence_dist=fluorescence_dist,
        num_waveforms=args.n_samples,
        waveform_length=args.waveform_length,
        amplitude_jitter=args.amplitude_jitter,
        seed=args.seed,
    )
    print(f"Generated {waveforms.shape[0]} waveforms.")
    print(f"PE distribution: min={pe_counts.min()}, max={pe_counts.max()}, "
          f"mean={pe_counts.mean():.2f}")

    # --- Step 5: Save ---
    samples_path = os.path.join(args.output_dir, "simulated_samples.txt")
    labels_path = os.path.join(args.output_dir, "simulated_labels.txt")
    pe_counts_path = os.path.join(args.output_dir, "pe_counts.txt")

    save_waveforms(waveforms, samples_path)
    save_waveforms(labels_1d, labels_path)

    np.savetxt(pe_counts_path, pe_counts, fmt="%d")
    print(f"PE counts saved to {pe_counts_path}")


if __name__ == "__main__":
    main()
