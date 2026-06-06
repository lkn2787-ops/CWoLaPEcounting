"""PMT single-photoelectron waveform simulation and Monte Carlo generation.

This module implements the analytical physics model for photomultiplier tube
(PMT) single-photoelectron (SPE) waveforms and provides tools for generating
large-scale Monte Carlo waveform datasets.

The SPE template is constructed from three components:

1. **Log-normal main peak** — models the primary PMT response.
2. **Fermi-gated overshoot** — slow after-pulse with fast/slow exponential
   decay and a Gaussian component.
3. **Reflection peak train** — 17 equally-spaced reflection peaks with
   geometrically decaying amplitudes.

Monte Carlo generation uses a two-stage Poisson sampling strategy that
combines uniform background hits with fluorescence-decay-distributed
signal hits.
"""

from typing import Callable, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

# Conditional import — cv2 is only needed for bilateral_filter
try:
    import cv2
    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False


# ---------------------------------------------------------------------------
# SPE template generation (analytical physics model)
# ---------------------------------------------------------------------------

def generate_spe_template(
    spe_length: int = 200,
    dt: float = 1.0,
    align: bool = True,
    plot: bool = False,
    output_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an analytical single-photoelectron waveform template.

    Parameters
    ----------
    spe_length:
        Length of the output waveform in time samples (default 200).
    dt:
        Time step in nanoseconds between samples (default 1.0 ns).
    align:
        If True, truncate leading zeros so the waveform starts at the first
        non-zero sample.
    plot:
        If True, display component and final-template plots.
    output_dir:
        Directory to save plots (only used when ``plot=True``).

    Returns
    -------
    tuple
        ``(spe_template, t)`` where ``spe_template`` is the 1D waveform
        array and ``t`` is the corresponding time axis in nanoseconds.
    """
    # --- Parameters ---
    U0_peak = 42.0       # Main peak amplitude (mV)
    tau = 8.4             # Log-normal location (ns)
    sigma = 0.28          # Log-normal shape
    t0_peak = 0.0         # Main peak offset (ns)

    # Time axis
    t = np.arange(0, spe_length, dt)

    # 1) Log-normal main peak
    U_peak = U0_peak * np.exp(
        -0.5 * (np.log((t - t0_peak + 1e-9) / tau) / sigma) ** 2
    )

    # 2) Overshoot (Fermi-gated composite)
    U0_peak_os = -42.0
    t0_U0 = 10.0
    tau_os = 10.0
    sigma_os = 1.0

    U_peak_os = U0_peak_os * np.exp(
        -0.5 * (np.log((t - t0_U0 + 1e-9) / tau_os) / sigma_os) ** 2
    )
    U_peak_os = np.nan_to_num(U_peak_os, nan=0.0)

    t0_os = 0.0
    U_fast_os = 0.11
    tau_fast = 45.0
    U_slow_os = 0.03
    tau_slow = 290.0
    U_gauss_os = 0.1
    gauss_sigma_os = 100.0

    fermi = 1.0 / (np.exp((t0_os - t) / 10.0) + 1.0)
    fast = (U_fast_os * fermi) * np.exp(-t / tau_fast)
    slow = (U_slow_os * fermi) * np.exp(-t / tau_slow)
    gauss = U_gauss_os * np.exp(-0.5 * ((t - t0_os) / gauss_sigma_os) ** 2)

    U_os = U_peak_os * (fast + slow + gauss)

    # 3) Reflection peaks (17 peaks, geometrically decaying)
    refl_amplitudes = [
        0.24, 0.18, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03,
        0.025, 0.02, 0.015, 0.010, 0.005, 0.0025, 0.001,
    ]
    refl_delay = 7.0  # ns spacing between reflections

    U_refl = np.zeros_like(t)
    for i, amp in enumerate(refl_amplitudes, start=1):
        shift = int(round(refl_delay * i / dt))
        if shift >= len(t):
            continue
        valid_idx = np.arange(shift, len(t))
        t_rel = t[valid_idx] - refl_delay * i
        refl_raw = amp * U0_peak * np.exp(
            -0.5 * (np.log((t_rel + 1e-9) / tau) / sigma) ** 2
        )
        U_refl[valid_idx] += refl_raw

    # 4) Compose full template
    spe_template = U_peak + U_os + U_refl

    # 5) Align (trim leading zeros)
    if align:
        nonzero = np.flatnonzero(np.abs(spe_template) > 1e-6)
        if nonzero.size > 0:
            spe_template = spe_template[nonzero[0]:]

    # 6) Pad or truncate to spe_length
    if len(spe_template) > spe_length:
        spe_template = spe_template[:spe_length]
    elif len(spe_template) < spe_length:
        padded = np.zeros(spe_length)
        padded[:len(spe_template)] = spe_template
        spe_template = padded

    t = np.arange(0, len(spe_template), dt)

    # 7) Optional plotting
    if plot:
        peak_idx = np.argmax(spe_template)
        plt.figure(figsize=(10, 6))
        plt.plot(t, spe_template, "k-", linewidth=2)
        plt.axvline(t[0], color="r", linestyle="--", alpha=0.5,
                    label=f"Start t={t[0]:.0f} ns, peak={t[peak_idx]:.1f} ns")
        plt.xlabel("Time [ns]")
        plt.ylabel("Amplitude [mV]")
        plt.title("Single Photoelectron Waveform Template")
        plt.legend()
        plt.grid(True)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(os.path.join(output_dir, "spe_template.png"), dpi=150)
        plt.show()

    return spe_template, t


# ---------------------------------------------------------------------------
# Waveform preprocessing
# ---------------------------------------------------------------------------

def apply_bilateral_filter(
    waveforms: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply OpenCV bilateral filter to each waveform in a batch.

    Bilateral filtering preserves edges (signal peaks) while smoothing
    noise, making it well-suited for PMT waveform preprocessing.

    Parameters
    ----------
    waveforms:
        2D array of shape ``(n_samples, n_timepoints)``.
    d:
        Filter diameter (pixel neighbourhood).
    sigma_color:
        Filter sigma in colour/intensity space.
    sigma_space:
        Filter sigma in coordinate space.

    Returns
    -------
    np.ndarray
        Filtered waveforms, same shape as input.

    Raises
    ------
    ImportError
        If ``opencv-python`` is not installed.
    """
    if not _HAS_CV2:
        raise ImportError(
            "opencv-python is required for bilateral filtering. "
            "Install with: pip install opencv-python"
        )
    return np.array([
        cv2.bilateralFilter(row.astype(np.float32), d, sigma_color, sigma_space)
        for row in waveforms
    ])


def compute_baseline_noise(
    waveforms: np.ndarray,
    baseline_start: int = 0,
    baseline_end: int = 100,
) -> Tuple[float, float]:
    """Estimate baseline mean and noise standard deviation.

    Uses the specified time window (typically early samples before any
    signal arrives) to characterize the electronic noise floor.

    Parameters
    ----------
    waveforms:
        2D array of shape ``(n_samples, n_timepoints)``.
    baseline_start:
        Start index of the baseline window (inclusive).
    baseline_end:
        End index of the baseline window (exclusive).

    Returns
    -------
    tuple
        ``(baseline_mean, noise_std)`` — both scalar floats.
    """
    baseline_region = waveforms[:, baseline_start:baseline_end]
    baseline_mean = float(np.mean(np.mean(baseline_region, axis=1)))
    noise_std = float(np.std(baseline_region))
    print(f"Baseline mean: {baseline_mean:.2f}, Noise STD: {noise_std:.2f}")
    return baseline_mean, noise_std


# ---------------------------------------------------------------------------
# Fluorescence time distribution
# ---------------------------------------------------------------------------

def extract_peak_time_distribution(
    waveforms: np.ndarray,
    threshold: float = 17.02,
) -> np.ndarray:
    """Extract peak hit-time distribution from real laser calibration data.

    Uses ``scipy.signal.find_peaks`` to locate photoelectron hits in each
    waveform and aggregates their timing to build a fluorescence decay
    probability distribution.

    Parameters
    ----------
    waveforms:
        2D array of real PMT waveforms, shape ``(n_samples, n_timepoints)``.
    threshold:
        Minimum peak height for ``find_peaks``.

    Returns
    -------
    np.ndarray
        1D array of peak time indices (not yet normalized into a PMF).
    """
    from scipy.signal import find_peaks

    all_peak_times = []
    for wave in waveforms:
        peaks, _ = find_peaks(wave, height=threshold)
        all_peak_times.extend(peaks.tolist())
    return np.array(all_peak_times)


def normalize_distribution(
    peak_times: np.ndarray,
    num_bins: int,
) -> np.ndarray:
    """Convert raw peak time samples into a normalized probability distribution.

    Parameters
    ----------
    peak_times:
        1D array of peak time indices.
    num_bins:
        Number of time bins (typically the waveform length).

    Returns
    -------
    np.ndarray
        1D probability array summing to 1, length ``num_bins``.
    """
    hist, _ = np.histogram(peak_times, bins=num_bins, range=(0, num_bins))
    prob = hist.astype(np.float64)
    prob /= prob.sum()
    return prob


# ---------------------------------------------------------------------------
# Monte Carlo waveform generation
# ---------------------------------------------------------------------------

def generate_mc_dataset(
    spe_template: np.ndarray,
    noise_std: float,
    fluorescence_dist: np.ndarray,
    num_waveforms: int = 1000,
    waveform_length: int = 1000,
    poisson_mean_uniform: float = 0.03,
    amplitude_jitter: float = 0.3,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a Monte Carlo waveform dataset with two-stage Poisson sampling.

    **Stage 1 — Uniform background hits:**
    Number of hits drawn from Poisson(``poisson_mean_uniform``) with
    uniformly-distributed hit times.  Models dark noise and stray photons.

    **Stage 2 — Fluorescence-decay signal hits:**
    Number of hits drawn uniformly from {0, 1, …, 10} with hit times
    sampled from ``fluorescence_dist``.  Models scintillation light.

    Each hit superposes a copy of the SPE template at the sampled time
    with a Gaussian amplitude jitter (σ = ``amplitude_jitter``).

    Parameters
    ----------
    spe_template:
        1D SPE template waveform array.
    noise_std:
        Standard deviation of Gaussian electronic noise.
    fluorescence_dist:
        1D probability distribution over time bins (must be normalized).
    num_waveforms:
        Number of waveforms to generate.
    waveform_length:
        Length of each output waveform in samples (default 1000).
    poisson_mean_uniform:
        Mean of the Poisson distribution for uniform hits.
    amplitude_jitter:
        Standard deviation of relative amplitude jitter (Gaussian around 1.0).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    tuple
        ``(waveforms, hit_times, pe_counts, labels_1d)`` where:
        - ``waveforms``: shape ``(num_waveforms, waveform_length)``.
        - ``hit_times``: 1D array of all hit time indices.
        - ``pe_counts``: 1D array of PE count per waveform.
        - ``labels_1d``: shape ``(num_waveforms, waveform_length)`` —
          per-sample, per-time-bin PE hit count.
    """
    rng = np.random.RandomState(seed)
    time_indices = np.arange(waveform_length)

    waveforms = np.zeros((num_waveforms, waveform_length))
    labels_1d = np.zeros((num_waveforms, waveform_length), dtype=int)
    pe_counts = np.zeros(num_waveforms, dtype=int)
    all_hit_times: list = []

    for i in range(num_waveforms):
        adc = rng.normal(0, noise_std, waveform_length)

        # Stage 1: Uniform hits
        pe1 = rng.poisson(poisson_mean_uniform)
        if pe1 > 0:
            hit_times1 = rng.uniform(0, waveform_length, pe1).astype(int)
            hit_times1 = np.clip(hit_times1, 0, waveform_length - 1)
            for t0 in hit_times1:
                labels_1d[i, t0] += 1
            _superpose_template(adc, spe_template, hit_times1, amplitude_jitter,
                                waveform_length, rng)
        else:
            hit_times1 = np.array([], dtype=int)

        # Stage 2: Fluorescence-decay hits
        pe2 = rng.randint(0, 11)
        if pe2 > 0:
            hit_times2 = rng.choice(
                time_indices, size=pe2, p=fluorescence_dist, replace=True
            )
            for t0 in hit_times2:
                labels_1d[i, t0] += 1
            _superpose_template(adc, spe_template, hit_times2, amplitude_jitter,
                                waveform_length, rng)
        else:
            hit_times2 = np.array([], dtype=int)

        all_hit_times.append(np.concatenate([hit_times1, hit_times2]))
        pe_counts[i] = pe1 + pe2
        waveforms[i] = adc

    return (
        waveforms,
        np.concatenate(all_hit_times) if all_hit_times else np.array([]),
        pe_counts,
        labels_1d,
    )


def _superpose_template(
    adc: np.ndarray,
    spe_template: np.ndarray,
    hit_times: np.ndarray,
    amplitude_jitter: float,
    waveform_length: int,
    rng: np.random.RandomState,
) -> None:
    """Superpose SPE template copies onto a waveform in-place."""
    for t0 in hit_times:
        amp = rng.normal(1.0, amplitude_jitter)
        end = min(waveform_length, t0 + len(spe_template))
        adc[t0:end] += spe_template[:end - t0] * amp


# ---------------------------------------------------------------------------
# I/O utilities
# ---------------------------------------------------------------------------

def save_waveforms(
    waveforms: np.ndarray,
    file_path: str,
    fmt: str = "%.6f",
) -> None:
    """Save waveform array to a space-separated text file.

    Parameters
    ----------
    waveforms:
        2D array of shape ``(n_samples, n_timepoints)``.
    file_path:
        Output file path.  Parent directories are created if needed.
    fmt:
        Format string for ``np.savetxt``.
    """
    import os

    folder = os.path.dirname(file_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    np.savetxt(file_path, waveforms, fmt=fmt)
    print(f"Saved {waveforms.shape[0]} waveforms to {file_path}")
