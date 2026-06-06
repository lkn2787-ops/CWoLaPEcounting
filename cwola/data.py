"""Data loading, preprocessing, and train/validation splitting utilities.

All waveform data is assumed to be stored as plain-text files with one
sample per row (space-separated floating-point values).  Label files
follow the same convention — each row contains one or more charge values
that are summed to obtain the total photoelectron count.
"""

from typing import List, Optional, Tuple

import numpy as np
import tensorflow as tf


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def load_waveforms(file_path: str, dtype: type = np.float32) -> np.ndarray:
    """Load waveform samples from a space-separated text file.

    Parameters
    ----------
    file_path:
        Path to the waveform file.  Each line is one sample.
    dtype:
        Desired NumPy dtype for the output array.

    Returns
    -------
    np.ndarray
        2D array of shape ``(n_samples, n_timepoints)``.
    """
    with open(file_path, "r") as f:
        lines = f.readlines()
    data = [list(map(float, line.strip().split())) for line in lines]
    return np.array(data, dtype=dtype)


def load_labels(file_path: str, dtype: type = np.float32) -> np.ndarray:
    """Load charge labels and compute total charge per sample.

    Each line in the label file may contain multiple charge values
    (e.g. from multiple photoelectrons).  They are summed per row.

    Parameters
    ----------
    file_path:
        Path to the label file.
    dtype:
        Desired dtype for the summed charges.

    Returns
    -------
    np.ndarray
        1D array of total charge per sample, shape ``(n_samples,)``.
    """
    with open(file_path, "r") as f:
        lines = f.readlines()
    charges = np.array(
        [sum(map(float, line.strip().split())) for line in lines], dtype=dtype
    )
    return charges


def load_raw_label_lines(file_path: str) -> List[str]:
    """Load label file as raw strings (one per line), preserving original text.

    Useful for cascade workflows where labels need to be forwarded to
    downstream processing steps without re-parsing.

    Parameters
    ----------
    file_path:
        Path to label file.

    Returns
    -------
    List[str]
        Raw lines from the file (trailing newlines stripped).
    """
    with open(file_path, "r") as f:
        return [line.strip() for line in f.readlines()]


# ---------------------------------------------------------------------------
# Label utilities
# ---------------------------------------------------------------------------

def binarize_labels(
    charges: np.ndarray, threshold: float = 0.0
) -> np.ndarray:
    """Convert continuous charge values to binary labels.

    Parameters
    ----------
    charges:
        1D array of total charge per sample.
    threshold:
        Samples with charge > threshold are labelled 1 (signal);
        all others are labelled 0 (noise).

    Returns
    -------
    np.ndarray
        Integer array of 0/1 labels.
    """
    charges_int = np.round(charges).astype(int)
    return (charges_int > threshold).astype(int)


def to_onehot(labels: np.ndarray, num_classes: int = 2) -> np.ndarray:
    """Convert integer labels to one-hot encoding.

    Parameters
    ----------
    labels:
        1D integer array of class indices.
    num_classes:
        Total number of classes.

    Returns
    -------
    np.ndarray
        2D one-hot encoded array of shape ``(n_samples, num_classes)``.
    """
    return tf.keras.utils.to_categorical(labels, num_classes)


def get_true_pe(raw_label_lines: List[str]) -> np.ndarray:
    """Compute integer photoelectron count from raw label lines.

    Each line's values are summed and rounded to the nearest integer.

    Parameters
    ----------
    raw_label_lines:
        List of strings, each containing space-separated charge values.

    Returns
    -------
    np.ndarray
        1D integer array of PE counts.
    """
    charges = np.array(
        [sum(map(float, line.split())) for line in raw_label_lines],
        dtype=np.float32,
    )
    return np.round(charges).astype(int)


# ---------------------------------------------------------------------------
# Train / validation splitting
# ---------------------------------------------------------------------------

def split_train_val(
    signal_waveforms: np.ndarray,
    noise_waveforms: np.ndarray,
    val_split: float = 0.1,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Merge signal and noise samples, shuffle, and split into train/val sets.

    Labels are assigned automatically: signal → 0, noise → 1.
    This is the CWoLa convention where the classifier learns to distinguish
    the two mixed populations rather than individual sample labels.

    Parameters
    ----------
    signal_waveforms:
        2D array of signal-enriched waveforms, shape ``(n_signal, 1000)``.
    noise_waveforms:
        2D array of noise-enriched waveforms, shape ``(n_noise, 1000)``.
    val_split:
        Fraction of data reserved for validation (0 < val_split < 1).
    random_seed:
        Seed for reproducible shuffling.

    Returns
    -------
    tuple
        ``(train_x, train_y, val_x, val_y, train_raw, val_raw)`` where:
        - ``*_x`` are reshaped to ``(n, 1000, 1)`` for model input.
        - ``*_y`` are one-hot encoded.
        - ``*_raw`` are the original 2D waveforms (no reshape).
    """
    # Merge
    raw = np.concatenate([signal_waveforms, noise_waveforms], axis=0)
    labels = np.concatenate(
        [np.zeros(signal_waveforms.shape[0]), np.ones(noise_waveforms.shape[0])],
        axis=0,
    )

    # Shuffle
    rng = np.random.RandomState(random_seed)
    indices = rng.permutation(len(raw))
    raw = raw[indices]
    labels = labels[indices]

    # Split
    split_idx = int(len(raw) * (1.0 - val_split))
    train_raw, val_raw = raw[:split_idx], raw[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]

    # Reshape
    train_x = train_raw.reshape(-1, 1000, 1).astype(np.float32)
    val_x = val_raw.reshape(-1, 1000, 1).astype(np.float32)

    # One-hot
    train_y = to_onehot(train_labels, num_classes=2)
    val_y = to_onehot(val_labels, num_classes=2)

    print(f"Total samples: {len(raw)}")
    print(f"Train samples: {train_x.shape[0]}, Val samples: {val_x.shape[0]}")
    return train_x, train_y, val_x, val_y, train_raw, val_raw


def split_train_val_supervised(
    signal_waveforms: np.ndarray,
    signal_charges: np.ndarray,
    noise_waveforms: np.ndarray,
    noise_charges: np.ndarray,
    val_split: float = 0.1,
    random_seed: int = 42,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Supervised version of split_train_val using ground-truth charge labels.

    Charge values are rounded to integers.  PE == 0 → noise (0), PE > 0 → signal (1).

    Parameters
    ----------
    signal_waveforms, noise_waveforms:
        2D waveform arrays.
    signal_charges, noise_charges:
        1D charge arrays (total charge per sample).
    val_split:
        Validation fraction.
    random_seed:
        Shuffle seed.

    Returns
    -------
    tuple
        ``(train_x, train_y, val_x, val_y, train_raw, val_raw,
        train_charge, val_charge)``.
    """
    raw = np.concatenate([signal_waveforms, noise_waveforms], axis=0)
    charge = np.concatenate([signal_charges, noise_charges], axis=0)

    binary_labels = binarize_labels(charge, threshold=0)

    rng = np.random.RandomState(random_seed)
    indices = rng.permutation(len(raw))
    raw = raw[indices]
    charge = charge[indices]
    binary_labels = binary_labels[indices]

    split_idx = int(len(raw) * (1.0 - val_split))
    train_raw, val_raw = raw[:split_idx], raw[split_idx:]
    train_charge, val_charge = charge[:split_idx], charge[split_idx:]
    train_binary, val_binary = binary_labels[:split_idx], binary_labels[split_idx:]

    train_x = train_raw.reshape(-1, 1000, 1).astype(np.float32)
    val_x = val_raw.reshape(-1, 1000, 1).astype(np.float32)
    train_y = to_onehot(train_binary, num_classes=2)
    val_y = to_onehot(val_binary, num_classes=2)

    print(f"Total: {len(raw)}, Train: {train_x.shape[0]}, Val: {val_x.shape[0]}")
    print(f"Signal (PE>0): {np.sum(binary_labels)}, Noise (PE==0): {np.sum(binary_labels == 0)}")
    return (
        train_x, train_y, val_x, val_y,
        train_raw, val_raw, train_charge, val_charge,
    )


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess_test_data(
    waveforms: np.ndarray,
    total_charges: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess test waveforms for model evaluation.

    Reshapes waveforms to ``(n, 1000, 1)`` and converts charge values to
    binary ground-truth labels (0 = noise, 1 = signal).

    Parameters
    ----------
    waveforms:
        Raw 2D waveforms, shape ``(n, 1000)``.
    total_charges:
        1D array of total charge per sample.

    Returns
    -------
    tuple
        ``(test_x, y_true)`` where ``test_x`` has shape ``(n, 1000, 1)``
        and ``y_true`` is a 1D binary array.
    """
    y_true = binarize_labels(total_charges, threshold=0)
    test_x = waveforms.reshape(-1, 1000, 1).astype(np.float32)
    return test_x, y_true
