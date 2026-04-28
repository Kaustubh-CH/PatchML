"""
Patch clamp data preprocessing pipeline.

Supports ABF (Axon Binary Format) and CSV inputs.
Outputs a standardized HDF5 archive per recording.
"""

import logging
import uuid
from pathlib import Path

import h5py
import numpy as np
import pyabf
from scipy.signal import butter, filtfilt, iirnotch

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Low-level filters
# --------------------------------------------------------------------------- #

def _butter_lowpass(data: np.ndarray, cutoff_hz: float, fs_hz: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs_hz
    normal_cutoff = cutoff_hz / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, data)


def _notch_filter(data: np.ndarray, freq_hz: float, fs_hz: float, quality: float = 30.0) -> np.ndarray:
    b, a = iirnotch(freq_hz, quality, fs_hz)
    return filtfilt(b, a, data)


# --------------------------------------------------------------------------- #
# Baseline correction
# --------------------------------------------------------------------------- #

def _baseline_correct(sweep: np.ndarray, baseline_samples: int = 500) -> np.ndarray:
    """Subtract mean of the first `baseline_samples` points from the sweep."""
    n = min(baseline_samples, len(sweep) // 10)
    return sweep - sweep[:n].mean()


# --------------------------------------------------------------------------- #
# ABF reader
# --------------------------------------------------------------------------- #

def _read_abf(path: Path) -> dict:
    """Load an ABF file and return a dict of arrays ready for preprocessing."""
    abf = pyabf.ABF(str(path))
    fs = abf.dataRate  # samples per second

    sweeps_voltage = []
    sweeps_current = []

    for sweep_idx in range(abf.sweepCount):
        abf.setSweep(sweep_idx, channel=0)
        voltage = abf.sweepY.copy()
        sweeps_voltage.append(voltage)

        # Channel 1 is typically the command current; fall back to zeros.
        try:
            abf.setSweep(sweep_idx, channel=1)
            current = abf.sweepY.copy()
        except Exception:
            current = np.zeros_like(voltage)
        sweeps_current.append(current)

    return {
        "sampling_rate_hz": float(fs),
        "sweeps_voltage": np.array(sweeps_voltage),   # (n_sweeps, n_samples)
        "sweeps_current": np.array(sweeps_current),
        "time_s": abf.sweepX.copy(),
        "voltage_units": abf.sweepUnitsY,
        "current_units": "pA",
        "source_format": "ABF",
        "abf_protocol": abf.protocol,
    }


def _read_csv(path: Path) -> dict:
    """
    Load a simple CSV where columns are time, voltage[, current].
    First row must be a header.
    """
    data = np.genfromtxt(str(path), delimiter=",", names=True)
    cols = data.dtype.names

    time_col = next((c for c in cols if "time" in c.lower()), cols[0])
    volt_col = next((c for c in cols if any(k in c.lower() for k in ("voltage", "vm", "v"))), cols[1])
    curr_col = next((c for c in cols if any(k in c.lower() for k in ("current", "im", "i"))), None)

    time = data[time_col]
    voltage = data[volt_col]
    current = data[curr_col] if curr_col else np.zeros_like(voltage)

    dt = float(np.median(np.diff(time)))
    fs = 1.0 / dt if dt > 0 else 1000.0

    return {
        "sampling_rate_hz": fs,
        "sweeps_voltage": voltage[np.newaxis, :],
        "sweeps_current": current[np.newaxis, :],
        "time_s": time,
        "voltage_units": "mV",
        "current_units": "pA",
        "source_format": "CSV",
        "abf_protocol": "",
    }


# --------------------------------------------------------------------------- #
# Main preprocessing entry point
# --------------------------------------------------------------------------- #

def preprocess(
    input_path: Path,
    output_dir: Path,
    lowpass_hz: float = 5000.0,
    notch_hz: float | None = 50.0,
    apply_baseline: bool = True,
    baseline_samples: int = 500,
) -> Path:
    """
    Preprocess a single patch-clamp recording file.

    Parameters
    ----------
    input_path   : path to the raw ABF or CSV file
    output_dir   : directory where the HDF5 output is written
    lowpass_hz   : low-pass filter cutoff in Hz (None = skip)
    notch_hz     : notch filter frequency in Hz (None = skip)
    apply_baseline : subtract pre-sweep baseline
    baseline_samples : number of samples to use for baseline estimation

    Returns
    -------
    Path to the generated .h5 file
    """
    suffix = input_path.suffix.lower()

    if suffix == ".abf":
        raw = _read_abf(input_path)
    elif suffix == ".csv":
        raw = _read_csv(input_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix!r}. Supported: .abf, .csv")

    fs = raw["sampling_rate_hz"]
    sweeps_v = raw["sweeps_voltage"].astype(np.float64)
    sweeps_i = raw["sweeps_current"].astype(np.float64)

    processed_v = np.empty_like(sweeps_v)
    for idx, sweep in enumerate(sweeps_v):
        s = sweep.copy()
        if apply_baseline:
            s = _baseline_correct(s, baseline_samples)
        if notch_hz is not None and fs > 2 * notch_hz:
            s = _notch_filter(s, notch_hz, fs)
        if lowpass_hz is not None and fs > 2 * lowpass_hz:
            s = _butter_lowpass(s, lowpass_hz, fs)
        processed_v[idx] = s

    output_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:8]
    out_path = output_dir / f"{input_path.stem}_{job_id}.h5"

    with h5py.File(out_path, "w") as hf:
        hf.attrs["source_file"] = input_path.name
        hf.attrs["source_format"] = raw["source_format"]
        hf.attrs["sampling_rate_hz"] = fs
        hf.attrs["voltage_units"] = raw["voltage_units"]
        hf.attrs["current_units"] = raw["current_units"]
        hf.attrs["abf_protocol"] = raw.get("abf_protocol", "")
        hf.attrs["lowpass_hz"] = lowpass_hz or 0
        hf.attrs["notch_hz"] = notch_hz or 0

        hf.create_dataset("time_s", data=raw["time_s"], compression="gzip")
        hf.create_dataset("sweeps_voltage_raw", data=sweeps_v, compression="gzip")
        hf.create_dataset("sweeps_voltage_processed", data=processed_v, compression="gzip")
        hf.create_dataset("sweeps_current", data=sweeps_i, compression="gzip")

    logger.info("Saved preprocessed recording to %s", out_path)
    return out_path
