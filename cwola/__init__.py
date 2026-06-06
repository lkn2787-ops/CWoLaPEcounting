"""CWoLaWaveRec — Weakly-supervised PMT Waveform Photon Counting via CWoLa.

CWoLa (Classification Without Labels) is a weakly-supervised learning
framework that trains classifiers using only the statistical distribution
difference between two mixed sample sets, without requiring per-sample
ground-truth labels.

This package provides:

- SPE waveform simulation and Monte Carlo dataset generation
- 6-layer Conv1D and ResNet50 1D model architectures
- CWoLa training utilities with custom Keras callbacks
- Evaluation metrics and cascade inference for multi-PE counting
- Visualization tools for waveforms and classification results
"""

__version__ = "1.0.0"

from .models import build_cnn_classifier, build_resnet50_1d
from .data import (
    load_waveforms,
    load_labels,
    load_raw_label_lines,
    split_train_val,
    split_train_val_supervised,
    binarize_labels,
    preprocess_test_data,
    get_true_pe,
)
from .training import (
    build_optimizer,
    create_callbacks,
    PlotLearningCurves,
    SaveWeightsEveryEpoch,
    CSVLoggerFormat,
    LearningRateCallback,
)
from .evaluation import (
    compute_metrics,
    threshold_predictions,
    CascadeInference,
)
from .visualization import (
    plot_waveforms,
    plot_average_waveform,
    plot_prediction_histogram,
    plot_predictions_by_label,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_charge_distribution,
)
