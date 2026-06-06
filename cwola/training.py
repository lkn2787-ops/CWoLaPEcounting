"""Training utilities: custom Keras callbacks, optimizers, and training loop.

This module provides the custom callbacks used across all CWoLaWaveRec
experiments plus convenience factories for building optimizers and
assembling standard callback sets.
"""

import os
import csv
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import Callback


# ---------------------------------------------------------------------------
# Callback: Log learning rate
# ---------------------------------------------------------------------------

class LearningRateCallback(Callback):
    """Log the current learning rate at the beginning of each epoch.

    The logged values are stored in ``self.model.learning_rates`` (a list)
    so they can be plotted after training.
    """

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        lr_schedule = self.model.optimizer.learning_rate
        if callable(lr_schedule):
            lr = float(lr_schedule(self.model.optimizer.iterations))
        else:
            lr = float(tf.keras.backend.get_value(lr_schedule))
        print(f"Epoch {epoch + 1:3d} — learning rate: {lr:.6f}")
        if not hasattr(self.model, "learning_rates"):
            self.model.learning_rates = []
        self.model.learning_rates.append(lr)


# ---------------------------------------------------------------------------
# Callback: Plot and save learning curves after each epoch
# ---------------------------------------------------------------------------

class PlotLearningCurves(Callback):
    """Plot and save training/validation loss and accuracy curves.

    The plot is updated and saved to disk after every epoch so training
    progress can be monitored in real time.
    """

    def __init__(self, save_dir: str = "./") -> None:
        super().__init__()
        self.save_dir = save_dir
        self.history: Dict[str, List[float]] = {
            "loss": [], "accuracy": [],
            "val_loss": [], "val_accuracy": [],
        }

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        logs = logs or {}
        for key in self.history:
            self.history[key].append(logs.get(key, 0.0))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(self.history["loss"], label="Train Loss")
        ax1.plot(self.history["val_loss"], label="Val Loss")
        ax1.set_title("Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True)

        ax2.plot(self.history["accuracy"], label="Train Acc")
        ax2.plot(self.history["val_accuracy"], label="Val Acc")
        ax2.set_title("Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.legend()
        ax2.grid(True)

        fig.tight_layout()
        fig.savefig(os.path.join(self.save_dir, "learning_curves.png"))
        plt.close(fig)


# ---------------------------------------------------------------------------
# Callback: Save weights every epoch
# ---------------------------------------------------------------------------

class SaveWeightsEveryEpoch(Callback):
    """Save model weights as a checkpoint file after each epoch.

    Files are named ``epoch_001_weights.weights.h5``, etc.
    """

    def __init__(self, save_dir: str = "epoch_weights") -> None:
        super().__init__()
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        filename = os.path.join(
            self.save_dir, f"epoch_{epoch + 1:03d}_weights.weights.h5"
        )
        self.model.save_weights(filename)
        print(f"Saved: {filename}")


# ---------------------------------------------------------------------------
# Callback: Custom CSV logger
# ---------------------------------------------------------------------------

class CSVLoggerFormat(Callback):
    """Log training metrics to a CSV file with custom float formatting.

    Similar to ``tf.keras.callbacks.CSVLogger`` but with configurable
    float precision and append mode.
    """

    def __init__(
        self,
        filename: str,
        separator: str = ",",
        append: bool = False,
        float_format: str = "%.4f",
    ) -> None:
        super().__init__()
        self.filename = filename
        self.separator = separator
        self.append = append
        self.float_format = float_format
        self._file: Any = None
        self._writer: Any = None
        self._keys: Optional[List[str]] = None

    def on_train_begin(self, logs: Optional[Dict[str, float]] = None) -> None:
        mode = "a" if self.append else "w"
        self._file = open(self.filename, mode, newline="")
        self._writer = csv.writer(self._file, delimiter=self.separator)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        logs = logs or {}
        if self._keys is None:
            self._keys = sorted(logs.keys())
            self._writer.writerow(["epoch"] + self._keys)

        row: List[str] = [str(epoch)]
        for key in self._keys:
            val = logs.get(key, "")
            if isinstance(val, float):
                row.append(self.float_format % val)
            else:
                row.append(str(val))
        self._writer.writerow(row)
        self._file.flush()

    def on_train_end(self, logs: Optional[Dict[str, float]] = None) -> None:
        if self._file:
            self._file.close()


# ---------------------------------------------------------------------------
# Optimizer factory
# ---------------------------------------------------------------------------

def build_optimizer(
    schedule: str = "cosine",
    initial_lr: float = 0.02,
    decay_steps: int = 50000,
    alpha: float = 0.0,
) -> tf.keras.optimizers.Optimizer:
    """Build an Adam optimizer with a learning-rate schedule.

    Parameters
    ----------
    schedule:
        LR schedule type.  Currently only ``"cosine"`` is supported.
    initial_lr:
        Initial (peak) learning rate.
    decay_steps:
        Number of steps over which the cosine decay occurs.
    alpha:
        Minimum LR as a fraction of ``initial_lr`` (0 = decay to zero).

    Returns
    -------
    tf.keras.optimizers.Adam
    """
    if schedule == "cosine":
        lr = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=initial_lr,
            decay_steps=decay_steps,
            alpha=alpha,
        )
    else:
        raise ValueError(f"Unknown schedule: {schedule!r}")
    return tf.keras.optimizers.Adam(learning_rate=lr)


# ---------------------------------------------------------------------------
# Callback factory
# ---------------------------------------------------------------------------

def create_callbacks(
    output_dir: str = "./output",
    csv_filename: str = "training_loss.csv",
    save_every_epoch: bool = True,
) -> List[Callback]:
    """Create a standard set of training callbacks.

    Parameters
    ----------
    output_dir:
        Directory for output files (created if missing).
    csv_filename:
        Name of the CSV log file.
    save_every_epoch:
        If True, include ``SaveWeightsEveryEpoch``.

    Returns
    -------
    list of Callback
    """
    os.makedirs(output_dir, exist_ok=True)

    callbacks: List[Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(output_dir, "best_model_weights.weights.h5"),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
            save_weights_only=True,
        ),
        CSVLoggerFormat(
            os.path.join(output_dir, csv_filename),
            append=True,
            float_format="%.4f",
        ),
        PlotLearningCurves(save_dir=output_dir),
        LearningRateCallback(),
    ]

    if save_every_epoch:
        callbacks.append(
            SaveWeightsEveryEpoch(
                save_dir=os.path.join(output_dir, "epoch_weights")
            )
        )

    return callbacks
