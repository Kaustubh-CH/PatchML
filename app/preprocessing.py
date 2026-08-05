"""
Patch clamp data preprocessing pipeline.

Supports ABF (Axon Binary Format) and CSV inputs.
Each recording is stored as an HDF5 archive containing all sweeps × all channels.
"""

import json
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


def _baseline_correct(sweep: np.ndarray, baseline_samples: int = 500) -> np.ndarray:
    n = min(baseline_samples, len(sweep) // 10)
    return sweep - sweep[:n].mean()


# --------------------------------------------------------------------------- #
# Readers — return a dict with sweeps shaped (n_sweeps, n_channels, n_samples)
# --------------------------------------------------------------------------- #

def _read_abf(path: Path) -> dict:
    abf = pyabf.ABF(str(path))
    fs = abf.dataRate

    n_sweeps = abf.sweepCount
    n_channels = abf.channelCount
    sweep_len = len(abf.sweepX)

    sweeps = np.empty((n_sweeps, n_channels, sweep_len), dtype=np.float32)
    for s in range(n_sweeps):
        for c in range(n_channels):
            abf.setSweep(s, channel=c)
            sweeps[s, c] = abf.sweepY

    return {
        "sampling_rate_hz": float(fs),
        "sweeps": sweeps,
        "time_s": abf.sweepX.copy().astype(np.float32),
        "channel_names": list(abf.adcNames),
        "channel_units": list(abf.adcUnits),
        "source_format": "ABF",
        "protocol": abf.protocol,
    }


def _read_csv(path: Path) -> dict:
    data = np.genfromtxt(str(path), delimiter=",", names=True)
    cols = list(data.dtype.names)

    time_col = next((c for c in cols if "time" in c.lower()), cols[0])
    other_cols = [c for c in cols if c != time_col]

    time = data[time_col].astype(np.float32)
    n_samples = len(time)
    n_channels = len(other_cols)

    sweeps = np.empty((1, n_channels, n_samples), dtype=np.float32)
    for i, c in enumerate(other_cols):
        sweeps[0, i] = data[c].astype(np.float32)

    dt = float(np.median(np.diff(time)))
    fs = 1.0 / dt if dt > 0 else 1000.0

    # Infer units from column names
    channel_units = []
    for c in other_cols:
        lc = c.lower()
        if "ma" in lc or "_ma" in lc:
            channel_units.append("mA")
        elif "pa" in lc:
            channel_units.append("pA")
        elif "mv" in lc:
            channel_units.append("mV")
        elif "current" in lc or "_im" in lc or c.lower() == "i":
            channel_units.append("pA")
        else:
            channel_units.append("mV")

    return {
        "sampling_rate_hz": fs,
        "sweeps": sweeps,
        "time_s": time,
        "channel_names": other_cols,
        "channel_units": channel_units,
        "source_format": "CSV",
        "protocol": "",
    }


# --------------------------------------------------------------------------- #
# Main preprocessing entry point
# --------------------------------------------------------------------------- #

def preprocess(
    input_path: Path,
    output_dir: Path,
    lowpass_hz: float | None = 5000.0,
    notch_hz: float | None = 50.0,
    apply_baseline: bool = False,   # off by default — destroys absolute Vm
    baseline_samples: int = 500,
) -> Path:
    suffix = input_path.suffix.lower()
    if suffix == ".abf":
        raw = _read_abf(input_path)
    elif suffix == ".csv":
        raw = _read_csv(input_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix!r}. Supported: .abf, .csv")

    fs = raw["sampling_rate_hz"]
    sweeps_raw = raw["sweeps"]
    processed = sweeps_raw.copy()

    n_sweeps, n_channels, _ = sweeps_raw.shape
    for s in range(n_sweeps):
        for c in range(n_channels):
            sig = processed[s, c].astype(np.float64)
            if apply_baseline:
                sig = _baseline_correct(sig, baseline_samples)
            if notch_hz is not None and fs > 2 * notch_hz:
                sig = _notch_filter(sig, notch_hz, fs)
            if lowpass_hz is not None and fs > 2 * lowpass_hz:
                sig = _butter_lowpass(sig, lowpass_hz, fs)
            processed[s, c] = sig.astype(np.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:8]
    safe_stem = input_path.stem.replace(" ", "_")
    out_path = output_dir / f"{safe_stem}__{job_id}.h5"

    with h5py.File(out_path, "w") as hf:
        hf.attrs["source_file"] = input_path.name
        hf.attrs["source_format"] = raw["source_format"]
        hf.attrs["sampling_rate_hz"] = fs
        hf.attrs["protocol"] = raw.get("protocol", "")
        hf.attrs["channel_names"] = json.dumps(raw["channel_names"])
        hf.attrs["channel_units"] = json.dumps(raw["channel_units"])
        hf.attrs["lowpass_hz"] = lowpass_hz or 0
        hf.attrs["notch_hz"] = notch_hz or 0
        hf.attrs["n_sweeps"] = n_sweeps
        hf.attrs["n_channels"] = n_channels

        hf.create_dataset("time_s", data=raw["time_s"], compression="gzip")
        hf.create_dataset("sweeps_raw", data=sweeps_raw, compression="gzip")
        hf.create_dataset("sweeps_processed", data=processed, compression="gzip")

    logger.info("Saved preprocessed recording to %s", out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Trace discovery + read helpers used by the API
# --------------------------------------------------------------------------- #

def list_traces(processed_dir: Path) -> list[dict]:
    """Walk the processed dir and return one entry per sweep in every HDF5 file."""
    traces = []
    for h5_path in sorted(processed_dir.glob("*.h5")):
        try:
            with h5py.File(h5_path, "r") as hf:
                n_sweeps = int(hf.attrs.get("n_sweeps", 0))
                source = str(hf.attrs.get("source_file", h5_path.name))
                fs = float(hf.attrs.get("sampling_rate_hz", 0))
                protocol = str(hf.attrs.get("protocol", ""))
                channel_names = json.loads(str(hf.attrs.get("channel_names", "[]")))
                channel_units = json.loads(str(hf.attrs.get("channel_units", "[]")))
                n_samples = int(hf["time_s"].shape[0])
                duration_s = float(hf["time_s"][-1] - hf["time_s"][0]) if n_samples else 0.0
        except Exception as exc:
            logger.warning("Skipping unreadable HDF5 %s: %s", h5_path, exc)
            continue

        for sweep_idx in range(n_sweeps):
            traces.append({
                "trace_id": f"{h5_path.stem}__sweep{sweep_idx}",
                "source_file": source,
                "h5_file": h5_path.name,
                "sweep_index": sweep_idx,
                "sampling_rate_hz": fs,
                "duration_s": duration_s,
                "n_samples": n_samples,
                "protocol": protocol,
                "channel_names": channel_names,
                "channel_units": channel_units,
            })
    return traces


def _resolve_trace(processed_dir: Path, trace_id: str) -> tuple[Path, int]:
    if "__sweep" not in trace_id:
        raise ValueError(f"Malformed trace_id: {trace_id}")
    stem, sweep_str = trace_id.rsplit("__sweep", 1)
    h5_path = processed_dir / f"{stem}.h5"
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 not found for trace {trace_id}")
    return h5_path, int(sweep_str)


def load_trace_arrays(
    processed_dir: Path,
    trace_id: str,
    max_points: int | None = 2000,
    channel: int = 0,
    use_processed: bool = False,   # raw by default — preserves absolute Vm
) -> dict:
    """Return time + signal arrays for one (sweep, channel), optionally downsampled."""
    h5_path, sweep_idx = _resolve_trace(processed_dir, trace_id)
    return _load_sweep(h5_path, sweep_idx, trace_id, max_points, channel, use_processed)


def load_sweep_arrays(
    base_dir: Path,
    rel_path: str,
    sweep_idx: int,
    max_points: int | None = 2000,
    channel: int = 0,
    use_processed: bool = False,
) -> dict:
    """
    Same payload as load_trace_arrays(), addressed by relative file path +
    sweep index instead of a trace_id. Used by the library (Processed tab),
    where a file may live in a subdirectory and the "<stem>__sweep<N>" id
    scheme would be ambiguous.
    """
    h5_path = _safe_rel_h5(base_dir, rel_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 not found: {rel_path}")
    trace_id = f"{Path(rel_path).stem}__sweep{sweep_idx}"
    return _load_sweep(h5_path, int(sweep_idx), trace_id, max_points, channel, use_processed)


def _load_sweep(
    h5_path: Path,
    sweep_idx: int,
    trace_id: str,
    max_points: int | None,
    channel: int,
    use_processed: bool,
) -> dict:
    with h5py.File(h5_path, "r") as hf:
        dset_name = "sweeps_processed" if use_processed else "sweeps_raw"
        n_sw, n_ch, _ = hf[dset_name].shape
        if not 0 <= sweep_idx < n_sw:
            raise ValueError(f"Sweep {sweep_idx} out of range (file has {n_sw}).")
        if not 0 <= channel < n_ch:
            raise ValueError(f"Channel {channel} out of range (file has {n_ch}).")
        signal = hf[dset_name][sweep_idx, channel, :].astype(np.float32)
        time = hf["time_s"][:].astype(np.float32)
        channel_names = json.loads(str(hf.attrs.get("channel_names", "[]")))
        channel_units = json.loads(str(hf.attrs.get("channel_units", "[]")))
        fs = float(hf.attrs.get("sampling_rate_hz", 0))
        n_channels = int(hf.attrs.get("n_channels", 1))

    if max_points and signal.size > max_points:
        stride = max(1, signal.size // max_points)
        signal = signal[::stride]
        time = time[::stride]

    return {
        "trace_id": trace_id,
        "sweep_index": sweep_idx,
        "channel_index": channel,
        "channel_name": channel_names[channel] if channel < len(channel_names) else f"ch{channel}",
        "channel_unit": channel_units[channel] if channel < len(channel_units) else "",
        "channel_names": channel_names,
        "channel_units": channel_units,
        "n_channels": n_channels,
        "sampling_rate_hz": fs,
        "time": time.tolist(),
        "signal": signal.tolist(),
    }


def compute_trace_details(processed_dir: Path, trace_id: str) -> dict:
    """Placeholder per-trace stats. Real electrophysiology features come later."""
    h5_path, sweep_idx = _resolve_trace(processed_dir, trace_id)
    with h5py.File(h5_path, "r") as hf:
        sweep = hf["sweeps_processed"][sweep_idx, 0, :]
        fs = float(hf.attrs.get("sampling_rate_hz", 0))
        sig = sweep.astype(np.float32)
        v_min = float(np.min(sig))
        v_max = float(np.max(sig))
        v_mean = float(np.mean(sig))
        v_std = float(np.std(sig))
        n_samples = int(sig.size)
        duration_s = n_samples / fs if fs > 0 else 0.0

    return {
        "trace_id": trace_id,
        "summary": {
            "min": round(v_min, 3),
            "max": round(v_max, 3),
            "mean": round(v_mean, 3),
            "std": round(v_std, 3),
            "n_samples": n_samples,
            "duration_s": round(duration_s, 4),
            "sampling_rate_hz": fs,
        },
        # Placeholder electrophysiology features — populated in a later stage.
        "features_placeholder": {
            "resting_membrane_potential_mV": -65.0,
            "spike_count": 0,
            "spike_threshold_mV": -45.0,
            "input_resistance_MOhm": 150.0,
            "sag_ratio": 0.85,
            "rheobase_pA": 50.0,
            "membrane_time_constant_ms": 22.0,
        },
        "notes": "Feature values are placeholders; real extraction lands with the Hugging Face model in Stage 2.",
    }


# --------------------------------------------------------------------------- #
# Cell-overview computations (STAT3-style single-cell figure)
# --------------------------------------------------------------------------- #

_AP_THRESHOLD_MV = -10.0
_AP_MIN_SEP_MS = 2.0


def _detect_voltage_channel(sweeps: np.ndarray) -> int:
    """
    Pick the channel whose grand mean lies in the typical resting-Vm range
    (-100..0 mV) and has nonzero variance. Falls back to channel 0 if none
    match. Channel/unit labels are unreliable in many ABFs, so we go by data.
    """
    n_sweeps, n_channels, _ = sweeps.shape
    best_idx, best_dist = 0, float("inf")
    for c in range(n_channels):
        data = sweeps[:, c, :]
        if float(np.std(data)) < 0.5:
            continue
        mean = float(np.mean(data))
        if -100.0 <= mean <= 0.0:
            dist = abs(mean - (-70.0))
            if dist < best_dist:
                best_dist, best_idx = dist, c
    return best_idx


def _detect_current_channel(sweeps: np.ndarray, exclude: int | None = None) -> int | None:
    """
    Pick the channel whose steady-state value varies most across sweeps —
    i.e. the one carrying the current-step protocol.
    """
    n_sweeps, n_channels, n_samples = sweeps.shape
    lo, hi = int(n_samples * 0.25), int(n_samples * 0.75)
    best_idx, best_var = None, -1.0
    for c in range(n_channels):
        if c == exclude:
            continue
        steady = sweeps[:, c, lo:hi].mean(axis=1)
        if float(np.std(sweeps[:, c, :])) < 0.5:
            continue
        v = float(np.std(steady))
        if v > best_var:
            best_var, best_idx = v, c
    return best_idx


def _spike_indices(v_mv: np.ndarray, fs: float, thr_mv: float = _AP_THRESHOLD_MV,
                   min_sep_ms: float = _AP_MIN_SEP_MS) -> np.ndarray:
    if v_mv.size < 3 or fs <= 0:
        return np.array([], dtype=int)
    crossings = np.where((v_mv[:-1] < thr_mv) & (v_mv[1:] >= thr_mv))[0] + 1
    if crossings.size == 0:
        return crossings
    min_sep = max(1, int((min_sep_ms / 1000.0) * fs))
    kept = [int(crossings[0])]
    for idx in crossings[1:]:
        if int(idx) - kept[-1] >= min_sep:
            kept.append(int(idx))
    return np.array(kept, dtype=int)


def _steady_state_current(current_trace: np.ndarray) -> float:
    n = current_trace.size
    if n == 0:
        return 0.0
    lo, hi = int(n * 0.25), int(n * 0.75)
    return float(np.mean(current_trace[lo:hi]))


def _first_ap_features(
    v_mv: np.ndarray,
    time_s: np.ndarray,
    fs: float,
    spike_indices: np.ndarray,
    window_pre_ms: float = 5.0,
    window_post_ms: float = 25.0,
    dvdt_threshold_mv_per_ms: float = 10.0,
) -> dict | None:
    """
    Compute first-AP features (threshold via dV/dt crossing, peak, amplitude,
    half-width, AHP) and return a short voltage / dV/dt window around the spike
    suitable for the first-AP detail and phase plots.
    """
    if spike_indices.size == 0 or fs <= 0 or v_mv.size < 5:
        return None

    n = v_mv.size
    pre_n = max(1, int(round(window_pre_ms / 1000.0 * fs)))
    post_n = max(1, int(round(window_post_ms / 1000.0 * fs)))
    upcross = int(spike_indices[0])

    peak_window_end = min(upcross + max(1, int(round(0.005 * fs))), n)
    if peak_window_end > upcross:
        peak_idx = upcross + int(np.argmax(v_mv[upcross:peak_window_end]))
    else:
        peak_idx = upcross
    peak_mv = float(v_mv[peak_idx])

    dt_s = 1.0 / fs
    dvdt_mv_per_s = np.gradient(v_mv.astype(np.float64), dt_s)
    dvdt_mv_per_ms = dvdt_mv_per_s / 1000.0

    thr_search_start = max(0, upcross - max(1, int(round(0.005 * fs))))
    thr_idx = thr_search_start
    for i in range(upcross, thr_search_start - 1, -1):
        if dvdt_mv_per_ms[i] < dvdt_threshold_mv_per_ms:
            thr_idx = i
            break
    threshold_mv = float(v_mv[thr_idx])
    amplitude_mv = peak_mv - threshold_mv

    half_v = (peak_mv + threshold_mv) / 2.0
    half_hi = min(peak_idx + max(1, int(round(0.01 * fs))), n)
    above = np.where(v_mv[thr_idx:half_hi] >= half_v)[0]
    half_width_ms = float(above[-1] - above[0]) / fs * 1000.0 if above.size >= 2 else None

    ahp_lo = min(peak_idx + max(1, int(round(0.001 * fs))), n - 1)
    ahp_hi = min(peak_idx + max(2, int(round(0.05 * fs))), n)
    if ahp_hi > ahp_lo + 1:
        ahp_min_mv = float(np.min(v_mv[ahp_lo:ahp_hi]))
        ahp_mv = ahp_min_mv - threshold_mv
    else:
        ahp_min_mv = None
        ahp_mv = None

    win_lo = max(0, thr_idx - pre_n)
    win_hi = min(n, peak_idx + post_n)
    win_t = time_s[win_lo:win_hi].astype(np.float32)
    win_v = v_mv[win_lo:win_hi].astype(np.float32)
    win_dvdt = dvdt_mv_per_ms[win_lo:win_hi].astype(np.float32)

    return {
        "threshold_mv": round(threshold_mv, 2),
        "peak_mv": round(peak_mv, 2),
        "amplitude_mv": round(amplitude_mv, 2),
        "half_width_ms": round(half_width_ms, 3) if half_width_ms is not None else None,
        "ahp_min_mv": round(ahp_min_mv, 2) if ahp_min_mv is not None else None,
        "ahp_mv": round(ahp_mv, 2) if ahp_mv is not None else None,
        "latency_s": round(float(time_s[upcross] - time_s[0]), 4),
        "threshold_idx_in_window": int(thr_idx - win_lo),
        "peak_idx_in_window": int(peak_idx - win_lo),
        "window_time_s": [round(float(x), 6) for x in win_t.tolist()],
        "window_voltage_mv": [round(float(x), 3) for x in win_v.tolist()],
        "window_dvdt_mv_per_ms": [round(float(x), 2) for x in win_dvdt.tolist()],
    }


def _safe_subdir(output_dir: Path, subdirectory: str | None) -> Path:
    """
    Resolve `output_dir / subdirectory` and verify the result stays inside
    output_dir. Returns output_dir unchanged if subdirectory is empty/None.
    Raises ValueError on traversal attempts or absolute paths.
    """
    if not subdirectory or not str(subdirectory).strip():
        return output_dir
    sub = str(subdirectory).strip().strip("/")
    if not sub:
        return output_dir
    sub_path = Path(sub)
    if sub_path.is_absolute() or any(part == ".." for part in sub_path.parts):
        raise ValueError(f"Invalid subdirectory: {subdirectory!r}")
    base_resolved = output_dir.resolve()
    target = (output_dir / sub_path).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError:
        raise ValueError(f"Subdirectory escapes storage root: {subdirectory!r}")
    return output_dir / sub_path


def commit_staged_hdf5(
    staged_path: Path,
    output_dir: Path,
    keep_sweeps: list[int],
    output_filename: str | None = None,
    metadata: dict | None = None,
    upload_dir: Path | None = None,
    subdirectory: str | None = None,
) -> Path:
    """
    Rewrite a staged HDF5 into output_dir keeping only the listed sweep indices.
    Time vector and per-channel metadata are preserved verbatim.

    If output_filename is provided, the committed file uses that name (with .h5
    appended if missing); any path components are stripped for safety.
    If metadata is provided, non-empty entries are saved as a JSON attribute.
    If upload_dir is provided, the originating raw file (identified via the
    staged file's `source_file` attr) is removed once the commit succeeds.
    If subdirectory is provided, the file is written to
    `output_dir / subdirectory / filename` (created if missing); traversal
    outside output_dir is rejected.
    """
    if not staged_path.exists():
        raise FileNotFoundError(f"Staged file not found: {staged_path}")

    target_dir = _safe_subdir(output_dir, subdirectory)
    target_dir.mkdir(parents=True, exist_ok=True)

    if output_filename and str(output_filename).strip():
        name = Path(str(output_filename).strip()).name
        if not name.lower().endswith(".h5"):
            name = f"{name}.h5"
    else:
        name = staged_path.name
    dst = target_dir / name

    clean_md = None
    if isinstance(metadata, dict):
        clean_md = {
            k: v for k, v in metadata.items()
            if v is not None and not (isinstance(v, str) and not v.strip())
        } or None

    raw_upload_name = ""
    with h5py.File(staged_path, "r") as src:
        n_total = int(src.attrs.get("n_sweeps", src["sweeps_raw"].shape[0]))
        keep = sorted({int(i) for i in keep_sweeps if 0 <= int(i) < n_total})
        if not keep:
            raise ValueError("No sweeps selected to commit.")
        raw_upload_name = str(src.attrs.get("source_file", "") or "")

        with h5py.File(dst, "w") as out:
            for k, v in src.attrs.items():
                out.attrs[k] = v
            out.attrs["n_sweeps"] = len(keep)
            out.attrs["kept_original_indices"] = json.dumps(keep)
            if clean_md:
                out.attrs["metadata"] = json.dumps(clean_md)
            out.create_dataset("time_s", data=src["time_s"][:], compression="gzip")
            out.create_dataset("sweeps_raw", data=src["sweeps_raw"][keep, :, :], compression="gzip")
            out.create_dataset("sweeps_processed", data=src["sweeps_processed"][keep, :, :], compression="gzip")

    if upload_dir is not None and raw_upload_name:
        raw = upload_dir / Path(raw_upload_name).name
        try:
            raw.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to remove raw upload %s: %s", raw, exc)

    logger.info("Committed %d/%d sweeps from %s → %s",
                len(keep), n_total, staged_path.name, dst)
    return dst


def compute_cell_overview(processed_dir: Path, h5_filename: str,
                          overlay_max_points: int = 800) -> dict:
    """
    Produce a STAT3-style overview for a single recording (one HDF5 file).

    Returns per-sweep features, an FI curve, a downsampled all-sweep overlay,
    and a cell-wide parameter table.
    """
    # h5_filename may be a path relative to processed_dir (library files live in
    # subdirectories); _safe_rel_h5 rejects anything escaping the root.
    h5_path = _safe_rel_h5(processed_dir, h5_filename)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 not found: {h5_filename}")

    with h5py.File(h5_path, "r") as hf:
        time = hf["time_s"][:].astype(np.float32)
        sweeps = hf["sweeps_raw"][:].astype(np.float32)  # raw — keeps absolute Vm
        fs = float(hf.attrs.get("sampling_rate_hz", 0.0))
        protocol = str(hf.attrs.get("protocol", ""))
        source_file = str(hf.attrs.get("source_file", h5_filename))
        channel_names = json.loads(str(hf.attrs.get("channel_names", "[]")))
        channel_units = json.loads(str(hf.attrs.get("channel_units", "[]")))

    n_sweeps, n_channels, n_samples = sweeps.shape

    v_idx = _detect_voltage_channel(sweeps)
    i_idx = _detect_current_channel(sweeps, exclude=v_idx)

    per_sweep = []
    for s in range(n_sweeps):
        v = sweeps[s, v_idx]
        cur_pa = (
            _steady_state_current(sweeps[s, i_idx])
            if i_idx is not None
            else float(s)
        )

        sp_idx = _spike_indices(v, fs)
        spike_times = time[sp_idx].tolist() if sp_idx.size else []
        isi_ms_arr = np.diff(time[sp_idx]) * 1000.0 if sp_idx.size >= 2 else np.array([], dtype=np.float32)
        isi_ms = isi_ms_arr.tolist()
        rmp_mv = float(np.mean(v[: max(1, int(fs * 0.05))]))  # first 50 ms

        ap_features = _first_ap_features(v, time, fs, sp_idx)
        latency_ms = (
            round(float(time[sp_idx[0]] - time[0]) * 1000.0, 2)
            if sp_idx.size else None
        )
        adaptation_index = (
            round(float(isi_ms_arr[-1] / isi_ms_arr[0]), 3)
            if isi_ms_arr.size >= 2 and isi_ms_arr[0] > 0 else None
        )
        mean_isi_ms = round(float(np.mean(isi_ms_arr)), 2) if isi_ms_arr.size else None
        mean_firing_rate_hz = (
            round(1000.0 / mean_isi_ms, 2) if mean_isi_ms and mean_isi_ms > 0 else None
        )

        per_sweep.append({
            "sweep_idx": s,
            "current_pA": round(cur_pa, 2),
            "n_ap": int(sp_idx.size),
            "spike_times_s": [round(t, 4) for t in spike_times],
            "isi_ms": [round(x, 3) for x in isi_ms],
            "rmp_mv": round(rmp_mv, 2),
            "v_min_mv": round(float(np.min(v)), 2),
            "v_max_mv": round(float(np.max(v)), 2),
            "latency_ms": latency_ms,
            "adaptation_index": adaptation_index,
            "mean_isi_ms": mean_isi_ms,
            "mean_firing_rate_hz": mean_firing_rate_hz,
            "ap_features": ap_features,
        })

    # FI curve
    fi_curve = {
        "current_pA": [p["current_pA"] for p in per_sweep],
        "n_ap": [p["n_ap"] for p in per_sweep],
    }

    rheobase_sweep_idx = next((p["sweep_idx"] for p in per_sweep if p["n_ap"] >= 1), None)
    rheobase_pA = per_sweep[rheobase_sweep_idx]["current_pA"] if rheobase_sweep_idx is not None else None

    no_spike_rmps = [p["rmp_mv"] for p in per_sweep if p["n_ap"] == 0]
    rmp_cell_mv = float(np.mean(no_spike_rmps)) if no_spike_rmps else None

    # AP-shape features from rheobase sweep (reuse the per-sweep helper)
    ap_threshold_mv = ap_amplitude_mv = ap_half_width_ms = ahp_amplitude_mv = None
    if rheobase_sweep_idx is not None:
        feats = per_sweep[rheobase_sweep_idx].get("ap_features")
        if feats:
            ap_threshold_mv = feats.get("threshold_mv")
            ap_amplitude_mv = feats.get("amplitude_mv")
            ap_half_width_ms = feats.get("half_width_ms")
            ahp_amplitude_mv = feats.get("ahp_mv")

    # Input resistance — slope of V over I across subthreshold sweeps
    input_resistance_mohm = None
    sub_pts = [(p["current_pA"], p["v_min_mv"] if p["current_pA"] < 0 else p["v_max_mv"])
               for p in per_sweep if p["n_ap"] == 0 and p["current_pA"] != 0]
    if len(sub_pts) >= 2:
        xs = np.array([x for x, _ in sub_pts])
        ys = np.array([y for _, y in sub_pts])
        try:
            slope = np.polyfit(xs, ys, 1)[0]   # mV per pA = GOhm
            input_resistance_mohm = round(float(slope) * 1000.0, 1)
        except Exception:
            input_resistance_mohm = None

    parameters = {
        "Input Resistance (MOhm)": input_resistance_mohm,
        "RMP (mV)": round(rmp_cell_mv, 2) if rmp_cell_mv is not None else None,
        "Rheobase (pA)": round(rheobase_pA, 1) if rheobase_pA is not None else None,
        "AP Threshold (mV)": ap_threshold_mv,
        "AP Amplitude (mV)": ap_amplitude_mv,
        "AP Half-Width (ms)": ap_half_width_ms,
        "AHP Amplitude (mV)": ahp_amplitude_mv,
    }

    # Downsampled overlay for plotting
    stride = max(1, n_samples // overlay_max_points)
    time_ds = time[::stride].astype(np.float32).tolist()
    overlay_sweeps = [
        {
            "sweep_idx": s,
            "current_pA": per_sweep[s]["current_pA"],
            "n_ap": per_sweep[s]["n_ap"],
            "voltage_mv": sweeps[s, v_idx, ::stride].astype(np.float32).tolist(),
        }
        for s in range(n_sweeps)
    ]

    return {
        "h5_file": h5_filename,
        "source_file": source_file,
        "protocol": protocol,
        "sampling_rate_hz": fs,
        "n_sweeps": n_sweeps,
        "voltage_channel": {"index": v_idx, "name": channel_names[v_idx], "unit": channel_units[v_idx]},
        "current_channel": (
            {"index": i_idx, "name": channel_names[i_idx], "unit": channel_units[i_idx]}
            if i_idx is not None else None
        ),
        "per_sweep": per_sweep,
        "fi_curve": fi_curve,
        "rheobase_sweep_idx": rheobase_sweep_idx,
        "parameters": parameters,
        "overlay": {"time_s": time_ds, "sweeps": overlay_sweeps},
    }


# --------------------------------------------------------------------------- #
# Library management — the committed HDF5s under OUTPUT_DIR
#
# The library is browsed RECURSIVELY, so a file is identified by its path
# relative to OUTPUT_DIR ("paula/2025_11/cell1.h5"), not by a bare filename.
# Every entry point below runs that relative path through _safe_rel_h5().
# --------------------------------------------------------------------------- #

def _safe_rel_h5(base_dir: Path, rel_path: str) -> Path:
    """
    Resolve `base_dir / rel_path` for a user-supplied relative path, verifying
    it stays inside base_dir and points at an .h5 file. Returns the absolute
    path. Raises ValueError on traversal, absolute paths, or a non-.h5 suffix.
    """
    raw = str(rel_path or "").strip()
    if not raw:
        raise ValueError("Empty file path.")
    # Check absoluteness BEFORE stripping slashes — otherwise "/etc/passwd.h5"
    # would be silently reinterpreted as a relative path inside the library.
    if Path(raw).is_absolute():
        raise ValueError(f"Absolute paths are not accepted: {rel_path!r}")
    rel = Path(raw.strip("/"))
    if not rel.parts or any(part == ".." for part in rel.parts):
        raise ValueError(f"Invalid file path: {rel_path!r}")
    if rel.suffix.lower() != ".h5":
        raise ValueError(f"Not an HDF5 file: {rel_path!r}")
    base_resolved = base_dir.resolve()
    target = (base_dir / rel).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError:
        raise ValueError(f"Path escapes storage root: {rel_path!r}")
    return base_dir / rel


def list_library_files(output_dir: Path) -> list[dict]:
    """
    Walk output_dir recursively and describe every committed HDF5 — enough for
    the Processed tab to render a list without opening each overview.

    Unlike list_traces(), this returns ONE entry per file (not per sweep), and
    it recurses into subdirectories.
    """
    entries: list[dict] = []
    if not output_dir.exists():
        return entries

    for h5_path in sorted(output_dir.rglob("*.h5")):
        if not h5_path.is_file():
            continue
        rel = h5_path.relative_to(output_dir)
        subdir = str(rel.parent) if str(rel.parent) != "." else ""
        try:
            stat = h5_path.stat()
            with h5py.File(h5_path, "r") as hf:
                metadata_raw = str(hf.attrs.get("metadata", "") or "")
                metadata = json.loads(metadata_raw) if metadata_raw else {}
                entry = {
                    "path": str(rel),
                    "name": h5_path.name,
                    "subdir": subdir,
                    "size_bytes": int(stat.st_size),
                    "modified": stat.st_mtime,
                    "source_file": str(hf.attrs.get("source_file", h5_path.name)),
                    "source_format": str(hf.attrs.get("source_format", "")),
                    "protocol": str(hf.attrs.get("protocol", "")),
                    "sampling_rate_hz": float(hf.attrs.get("sampling_rate_hz", 0.0)),
                    "n_sweeps": int(hf.attrs.get("n_sweeps", 0)),
                    "n_channels": int(hf.attrs.get("n_channels", 0)),
                    "metadata": metadata if isinstance(metadata, dict) else {},
                }
        except Exception as exc:
            logger.warning("Skipping unreadable HDF5 %s: %s", h5_path, exc)
            continue
        entries.append(entry)
    return entries


def read_h5_metadata(output_dir: Path, rel_path: str) -> dict:
    """Return the free-form `metadata` attr of a committed file (empty if unset)."""
    h5_path = _safe_rel_h5(output_dir, rel_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 not found: {rel_path}")
    with h5py.File(h5_path, "r") as hf:
        raw = str(hf.attrs.get("metadata", "") or "")
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def update_h5_metadata(output_dir: Path, rel_path: str, metadata: dict) -> dict:
    """
    Overwrite the `metadata` attr of a committed file in place.

    Blank/None values are dropped, so clearing a field in the UI removes the key.
    Opened in "r+" mode — only the attribute is rewritten; the sweep datasets are
    never touched.
    """
    h5_path = _safe_rel_h5(output_dir, rel_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 not found: {rel_path}")
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object.")

    clean = {
        str(k): v for k, v in metadata.items()
        if v is not None and not (isinstance(v, str) and not v.strip())
    }
    with h5py.File(h5_path, "r+") as hf:
        if clean:
            hf.attrs["metadata"] = json.dumps(clean)
        elif "metadata" in hf.attrs:
            del hf.attrs["metadata"]

    logger.info("Updated metadata on %s (%d field(s))", rel_path, len(clean))
    return clean


def move_h5(output_dir: Path, rel_path: str,
            new_filename: str | None = None,
            new_subdirectory: str | None = None) -> Path:
    """
    Rename and/or move a committed file within output_dir. Returns the new path.

    `new_subdirectory` of None keeps the current directory; "" moves the file to
    the library root. Empty parent directories left behind are removed.
    """
    src = _safe_rel_h5(output_dir, rel_path)
    if not src.exists():
        raise FileNotFoundError(f"HDF5 not found: {rel_path}")

    if new_filename and str(new_filename).strip():
        name = Path(str(new_filename).strip()).name
        if not name.lower().endswith(".h5"):
            name = f"{name}.h5"
    else:
        name = src.name

    if new_subdirectory is None:
        target_dir = src.parent
    else:
        target_dir = _safe_subdir(output_dir, new_subdirectory)

    dst = target_dir / name
    if dst.resolve() == src.resolve():
        return dst
    if dst.exists():
        raise ValueError(f"A file named {name!r} already exists at that location.")

    target_dir.mkdir(parents=True, exist_ok=True)
    src.rename(dst)

    # Tidy up a directory the move just emptied (never the library root itself)
    old_parent = src.parent
    if old_parent.resolve() != output_dir.resolve():
        try:
            old_parent.rmdir()
        except OSError:
            pass  # not empty — fine

    logger.info("Moved %s → %s", rel_path, dst.relative_to(output_dir))
    return dst


def delete_h5(output_dir: Path, rel_path: str) -> str:
    """Delete one committed file from the library. Returns the path removed."""
    h5_path = _safe_rel_h5(output_dir, rel_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 not found: {rel_path}")
    h5_path.unlink()

    parent = h5_path.parent
    if parent.resolve() != output_dir.resolve():
        try:
            parent.rmdir()
        except OSError:
            pass

    logger.info("Deleted %s from library", rel_path)
    return str(rel_path)


# --------------------------------------------------------------------------- #
# Staging cleanup
# --------------------------------------------------------------------------- #

def discard_staged(staging_dir: Path, h5_filename: str,
                   upload_dir: Path | None = None) -> dict:
    """
    Delete a staged HDF5 and — unlike a bare unlink — the raw upload it came
    from. Without this the .abf in uploads/ is orphaned forever, since only a
    successful commit used to clean it up.
    """
    name = Path(str(h5_filename)).name
    staged = staging_dir / name

    raw_upload_name = ""
    if staged.exists():
        try:
            with h5py.File(staged, "r") as hf:
                raw_upload_name = str(hf.attrs.get("source_file", "") or "")
        except Exception as exc:
            logger.warning("Could not read source_file from %s: %s", staged, exc)
        staged.unlink(missing_ok=True)

    removed_raw = None
    if upload_dir is not None and raw_upload_name:
        raw = upload_dir / Path(raw_upload_name).name
        try:
            if raw.exists():
                raw.unlink()
                removed_raw = raw.name
        except OSError as exc:
            logger.warning("Failed to remove raw upload %s: %s", raw, exc)

    return {"discarded": name, "removed_upload": removed_raw}
