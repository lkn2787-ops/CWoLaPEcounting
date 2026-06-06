# CWoLaWaveRec — Weakly-Supervised PMT Waveform Photon Counting

[![DOI](https://img.shields.io/badge/DOI-10.12677%2FCSA.2026.165167-blue)](https://doi.org/10.12677/csa.2026.165167)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.11%2B-orange)](https://www.tensorflow.org/)

**CWoLaWaveRec** provides a weakly-supervised deep learning method for
photomultiplier tube (PMT) waveform photon counting.  It uses
**Classification Without Labels (CWoLa)** theory to train classifiers
without requiring per-sample ground-truth labels — only the statistical
distribution difference between two mixed sample sets.

> 📄 **Published in** *Applied Sciences* — [DOI: 10.12677/CSA.2026.165167](https://doi.org/10.12677/csa.2026.165167)

---

## Key Innovation

| Challenge | CWoLa Solution |
|-----------|---------------|
| Ground-truth PE labels are unavailable in real experiments | Trains on two mixed-population samples with different signal/noise ratios |
| Multiple photons arriving within nanosecond windows are hard to resolve | Cascade binary classifiers progressively separate 0 PE → ≥10 PE |
| Training sample contamination degrades performance | Robust to up to 5% label noise in training data |

### Results at a Glance

| Metric | Value |
|--------|-------|
| Noise discrimination accuracy | **99.89%** |
| Low-PE (1–3 PE) classification accuracy | **> 89%** |
| 1–10 PE reconstruction resolution | Significantly better than traditional charge estimation |
| Gap to fully-supervised ResNet50 | Narrow — competitive performance without labels |

---

## Quick Start

### Installation

```bash
git clone https://github.com/your-username/cwola-wave.git
cd cwola-wave
pip install -r requirements.txt
pip install -e .          # install cwola package in development mode
```

### 4-Line Demo

```python
from cwola import build_cnn_classifier, split_train_val, build_optimizer
from cwola.data import load_waveforms

signal = load_waveforms("data/signal.txt")
noise  = load_waveforms("data/noise.txt")
train_x, train_y, val_x, val_y, _, _ = split_train_val(signal, noise)

model = build_cnn_classifier(input_shape=(1000, 1), num_classes=2)
model.compile(loss="categorical_crossentropy",
              optimizer=build_optimizer(), metrics=["accuracy"])
model.fit(train_x, train_y, batch_size=128, epochs=100,
          validation_data=(val_x, val_y))
```

See [`examples/quickstart.py`](examples/quickstart.py) for a complete
end-to-end pipeline (data generation → training → evaluation).

---

## Project Structure

```
cwola_wave/
├── README.md                    # This file
├── README-CH.md                 # Chinese documentation
├── requirements.txt             # Python dependencies
├── setup.py                     # Package installer
├── LICENSE                      # MIT License
│
├── cwola/                       # Main Python package
│   ├── __init__.py              # Public API
│   ├── models.py                # CNN & ResNet50 architectures
│   ├── data.py                  # Data loading & preprocessing
│   ├── waveform.py              # SPE template & MC simulation
│   ├── training.py              # Callbacks & optimizer factory
│   ├── evaluation.py            # Metrics & cascade inference
│   └── visualization.py         # Plotting utilities
│
├── scripts/                     # CLI entry points
│   ├── generate_data.py         # Generate simulated PMT waveforms
│   ├── train_cwola.py           # Train a CWoLa binary classifier
│   ├── test_cwola.py            # Evaluate a trained model
│   └── run_cascade.py           # Cascade multi-PE inference
│
└── examples/
    └── quickstart.py            # End-to-end demo
```

---

## Methodology

### CWoLa Core Principle

CWoLa (Classification Without Labels) trains a binary classifier using
**two mixed sample sets** with different signal-to-noise mixing ratios
(*F*₁ and *F*₂).  The key insight: if the two sets differ in their
composition, a decision boundary can be learned that separates the
underlying signal and noise distributions — even though no individual
sample has a ground-truth label.

### Cascade Photon Counting Architecture

```
Input Waveform
      │
      ▼
┌─────────────────┐
│  0PE vs ≥1PE    │──▶ 0PE (noise)
└────────┬────────┘
         │ ≥1PE
         ▼
┌─────────────────┐
│  1PE vs ≥2PE    │──▶ 1PE
└────────┬────────┘
         │ ≥2PE
         ▼
        ...
         │
         ▼
┌─────────────────┐
│  9PE vs ≥10PE   │──▶ 9PE
└────────┬────────┘
         │ ≥10PE
         ▼
       ≥10PE
```

Each stage is an independently trained CWoLa binary classifier.  The
final output is an 11-class PE count (0–10, where 10 = ≥10 PE).

---

## Usage

### 1. Generate Simulated Data

```bash
python scripts/generate_data.py \
    --n_samples 600000 \
    --output_dir ./data/
```

### 2. Train a CWoLa Binary Classifier

```bash
python scripts/train_cwola.py \
    --signal_file ./data/signal_train.txt \
    --noise_file ./data/noise_train.txt \
    --epochs 100 \
    --batch_size 128 \
    --output_dir ./output/cwola_2class/
```

### 3. Evaluate the Model

```bash
python scripts/test_cwola.py \
    --test_samples ./data/test_waveforms.txt \
    --test_labels ./data/test_labels.txt \
    --model_weights ./output/cwola_2class/best_model_weights.weights.h5 \
    --threshold 0.5 \
    --output_dir ./output/eval/
```

### 4. Cascade Multi-PE Photon Counting

```bash
# Train individual binary classifiers for each PE level
for k in 0 1 2 3 4 5 6 7 8 9; do
    python scripts/train_cwola.py \
        --signal_file ./data/signal_${k}pe.txt \
        --noise_file ./data/noise_${k}pe.txt \
        --output_dir ./output/cascade/model_${k}PE/
done

# Run cascade inference
python scripts/run_cascade.py \
    --test_samples ./data/test_waveforms.txt \
    --test_labels ./data/test_labels.txt \
    --model_dir ./output/cascade/ \
    --thresholds 0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5 \
    --output_dir ./output/cascade_eval/
```

---

## API Reference

### Models

| Function | Description |
|----------|-------------|
| `build_cnn_classifier(input_shape, filter_config, num_classes)` | 6-layer Conv1D classifier |
| `build_resnet50_1d(input_shape, num_classes)` | 1D ResNet50 baseline |

### Data

| Function | Description |
|----------|-------------|
| `load_waveforms(file_path)` | Load waveforms from text file |
| `load_labels(file_path)` | Load charge labels and compute totals |
| `split_train_val(signal, noise, val_split)` | Merge, shuffle, split into train/val |
| `preprocess_test_data(waveforms, charges)` | Preprocess test waveforms |

### Training

| Function / Class | Description |
|------------------|-------------|
| `build_optimizer(schedule, initial_lr, decay_steps)` | Adam + cosine decay |
| `create_callbacks(output_dir)` | Standard callback set |
| `PlotLearningCurves` | Real-time learning curve callback |
| `SaveWeightsEveryEpoch` | Per-epoch weight checkpoint |

### Evaluation

| Function / Class | Description |
|------------------|-------------|
| `compute_metrics(y_true, y_pred)` | Accuracy, precision, recall, F1 |
| `threshold_predictions(probs, threshold)` | Softmax → hard labels |
| `CascadeInference(model_paths, thresholds)` | Multi-PE cascade engine |

### Waveform Simulation

| Function | Description |
|----------|-------------|
| `generate_spe_template()` | Analytical SPE waveform template |
| `apply_bilateral_filter(waveforms)` | Bilateral filter denoising |
| `compute_baseline_noise(waveforms)` | Noise floor estimation |
| `generate_mc_dataset(spe_template, noise_std, ...)` | Monte Carlo dataset generation |

---

## Dependencies

- Python ≥ 3.8
- TensorFlow ≥ 2.11
- NumPy, SciPy, scikit-learn
- Matplotlib, Seaborn (visualization)
- OpenCV (`opencv-python`, optional — for bilateral filtering)
- PyWavelets, h5py, pandas, PyYAML

Install all dependencies with:

```bash
pip install -r requirements.txt
```

---

## Research Background

Photomultiplier tubes (PMTs) are widely used for photon detection in
particle physics experiments such as **JUNO**.  The accuracy of PMT
waveform reconstruction directly affects the detector's spatial and
energy resolution.  The key challenge is resolving individual
photoelectrons when multiple photons arrive within nanosecond-scale
time windows.

Traditional methods rely on detector-specific prior knowledge, while
supervised deep learning — despite superior performance — is limited
by the difficulty of obtaining ground-truth photon information from
real experimental data.

CWoLaWaveRec bridges this gap: it achieves near-supervised performance
using only mixed-sample statistics, making it immediately applicable to
real-world large-scale physics experiments.

---

## Citation

If this work is helpful to your research, please cite:

```bibtex
@article{CWoLaWaveRec2026,
  title     = {Waveform Photon Counting Research Based on Classification Without Labels},
  journal   = {Applied Sciences},
  doi       = {10.12677/CSA.2026.165167},
  year      = {2026}
}
```

**Related resources:**
- [JUNO Experiment](https://www.juno.ihep.ac.cn/)
- CWoLa Theory: Cahn, R.N., Silvestrini, P. *"Supervised Classification from Mixed Samples"*, arXiv:1711.11553

---

## License

This project is licensed under the [MIT License](LICENSE) — free for
academic and commercial use.
