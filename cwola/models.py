"""CNN and ResNet50 model architectures for 1D waveform classification.

This module provides the two core neural network architectures used in
the CWoLaWaveRec project:

- ``build_cnn_classifier``: A lightweight 6-layer Conv1D classifier used
  for all CWoLa binary classification experiments.
- ``build_resnet50_1d``: A 1D ResNet50 with bottleneck blocks used as
  the fully-supervised baseline for performance comparison.
"""

from typing import Dict, Optional, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_FILTER_CONFIG: Dict[str, int] = {
    "cnn_l1": 32,
    "cnn_l2": 64,
    "cnn_l3": 64,
    "cnn_l4": 128,
    "cnn_l5": 256,
    "cnn_l6": 256,
}

DEFAULT_INPUT_SHAPE: Tuple[int, int] = (1000, 1)


# ---------------------------------------------------------------------------
# 6-layer Conv1D classifier (CWoLa workhorse)
# ---------------------------------------------------------------------------

def build_cnn_classifier(
    input_shape: Tuple[int, int] = DEFAULT_INPUT_SHAPE,
    filter_config: Optional[Dict[str, int]] = None,
    num_classes: int = 2,
    l2_reg: float = 0.0,
    name: str = "cnn_classifier",
) -> models.Model:
    """Build a 6-layer Conv1D classifier for waveform classification.

    Each convolutional stage consists of:
        Conv1D → BatchNormalization → ReLU → MaxPooling1D

    After 6 stages the feature maps are flattened and passed through a
    Dense(softmax) output layer.

    Parameters
    ----------
    input_shape:
        Shape of a single input sample, e.g. ``(1000, 1)`` for 1000-point
        waveforms with 1 channel.
    filter_config:
        Dictionary mapping stage names to filter counts. Keys must be
        ``cnn_l1`` through ``cnn_l6``.  Defaults to
        ``{cnn_l1:32, cnn_l2:64, cnn_l3:64, cnn_l4:128, cnn_l5:256,
        cnn_l6:256}``.
    num_classes:
        Number of output classes (2 for binary classification).
    l2_reg:
        L2 regularization factor applied to all Conv1D and Dense layers.
    name:
        Model name (used as the Keras model name).

    Returns
    -------
    tf.keras.Model
        Compiled-ready (but not compiled) Keras functional model.
    """
    if filter_config is None:
        filter_config = DEFAULT_FILTER_CONFIG

    kernel_reg = regularizers.l2(l2_reg) if l2_reg > 0 else None
    inputs = layers.Input(shape=input_shape, name="waveform_input")
    x = inputs

    stage_configs = [
        ("cnn_l1", 15, 2, "cnv1"),
        ("cnn_l2", 3, 2, "cnv2"),
        ("cnn_l3", 3, 2, "cnv3"),
        ("cnn_l4", 3, 2, "cnv4"),
        ("cnn_l5", 3, 2, "cnv5"),
        ("cnn_l6", 3, 2, "cnv6"),
    ]

    for i, (filter_key, kernel_size, stride, layer_name) in enumerate(
        stage_configs, start=1
    ):
        x = layers.Conv1D(
            filters=filter_config[filter_key],
            kernel_size=kernel_size,
            strides=stride,
            activation="relu",
            kernel_initializer="glorot_uniform",
            kernel_regularizer=kernel_reg,
            name=layer_name,
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=3, strides=1, padding="same")(x)

    x = layers.Flatten()(x)
    outputs = layers.Dense(
        units=num_classes,
        activation="softmax",
        kernel_initializer="glorot_uniform",
        kernel_regularizer=kernel_reg,
        name="classifier_output",
    )(x)

    return models.Model(inputs=inputs, outputs=outputs, name=name)


# ---------------------------------------------------------------------------
# 1D ResNet50 (supervised baseline)
# ---------------------------------------------------------------------------

def _identity_block_1d(
    x: tf.Tensor, filters: Tuple[int, int, int], kernel_size: int
) -> tf.Tensor:
    """ResNet identity block (no downsampling in the shortcut).

    Parameters
    ----------
    x:
        Input tensor.
    filters:
        3-tuple ``(f1, f2, f3)`` — number of filters in the three conv layers.
    kernel_size:
        Kernel size for the middle (spatial) convolution.

    Returns
    -------
    tf.Tensor
        Output tensor with same spatial dimensions as input.
    """
    f1, f2, f3 = filters
    shortcut = x

    x = layers.Conv1D(f1, 1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv1D(f2, kernel_size, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv1D(f3, 1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    return x


def _conv_block_1d(
    x: tf.Tensor,
    filters: Tuple[int, int, int],
    kernel_size: int,
    strides: int = 2,
) -> tf.Tensor:
    """ResNet convolution block (with downsampling via the shortcut).

    Parameters
    ----------
    x:
        Input tensor.
    filters:
        3-tuple ``(f1, f2, f3)``.
    kernel_size:
        Kernel size for the middle convolution.
    strides:
        Stride for the first convolution and the shortcut.  Default 2.

    Returns
    -------
    tf.Tensor
        Output tensor (spatial dimensions halved when strides=2).
    """
    f1, f2, f3 = filters
    shortcut = x

    x = layers.Conv1D(f1, 1, strides=strides, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv1D(f2, kernel_size, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv1D(f3, 1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    shortcut = layers.Conv1D(f3, 1, strides=strides, padding="same", use_bias=False)(
        shortcut
    )
    shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    return x


def build_resnet50_1d(
    input_shape: Tuple[int, int] = DEFAULT_INPUT_SHAPE,
    num_classes: int = 10,
    name: str = "resnet50_1d",
) -> models.Model:
    """Build a 1D ResNet50 with bottleneck blocks.

    Architecture summary::

        Stem: Conv1D(64,7,s=2) → BN → ReLU → MaxPool(3,s=2)
        Stage1: conv_block(×1) + identity_block(×2)   [64, 64, 256]
        Stage2: conv_block(×1) + identity_block(×3)   [128,128,512]
        Stage3: conv_block(×1) + identity_block(×5)   [256,256,1024]
        Stage4: conv_block(×1) + identity_block(×2)   [512,512,2048]
        Head: GlobalAveragePooling1D → Dense(num_classes, softmax)

    Parameters
    ----------
    input_shape:
        Input sample shape, e.g. ``(1000, 1)``.
    num_classes:
        Number of output classes.
    name:
        Keras model name.

    Returns
    -------
    tf.keras.Model
    """
    inputs = layers.Input(shape=input_shape, name="waveform_input")

    # --- Stem ---
    x = layers.Conv1D(64, 7, strides=2, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(3, strides=2, padding="same")(x)

    # --- Stage 1 ---
    x = _conv_block_1d(x, [64, 64, 256], 3, strides=1)
    for _ in range(2):
        x = _identity_block_1d(x, [64, 64, 256], 3)

    # --- Stage 2 ---
    x = _conv_block_1d(x, [128, 128, 512], 3, strides=2)
    for _ in range(3):
        x = _identity_block_1d(x, [128, 128, 512], 3)

    # --- Stage 3 ---
    x = _conv_block_1d(x, [256, 256, 1024], 3, strides=2)
    for _ in range(5):
        x = _identity_block_1d(x, [256, 256, 1024], 3)

    # --- Stage 4 ---
    x = _conv_block_1d(x, [512, 512, 2048], 3, strides=2)
    for _ in range(2):
        x = _identity_block_1d(x, [512, 512, 2048], 3)

    # --- Head ---
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs, name=name)
