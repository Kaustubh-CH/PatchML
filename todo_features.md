# TODO — placeholders, fabricated values, and hardcoded constants

An audit of every value in the codebase that is invented, guessed, or frozen at a
magic number. Grouped by how dangerous it is: the top section returns fake data to
callers, the middle sections are real analysis resting on unvalidated assumptions,
the bottom is housekeeping.

Line numbers are against the state of `main` at the time of writing.

---

## 1. Fabricated data returned to callers

These are not "defaults" — they are made-up numbers that look like measurements.

### 1.1 `compute_trace_details()` returns a canned feature set

`app/preprocessing.py:288` — the `features_placeholder` block is constant for every
trace in the system, regardless of the recording:

| Field | Hardcoded value |
|---|---|
| `resting_membrane_potential_mV` | `-65.0` |
| `spike_count` | `0` |
| `spike_threshold_mV` | `-45.0` |
| `input_resistance_MOhm` | `150.0` |
| `sag_ratio` | `0.85` |
| `rheobase_pA` | `50.0` |
| `membrane_time_constant_ms` | `22.0` |

Served by `GET /traces/{id}/details`. The `notes` field does say the values are
placeholders, and the UI never calls this endpoint — but it is a public route that
returns plausible-looking ephys numbers to anything that asks.

**Note the irony:** `compute_cell_overview()` already computes RMP, spike count, AP
threshold, rheobase, and input resistance *for real*. Four of the seven fields above
could be replaced with genuine values today.

- [ ] Either wire this endpoint to the real per-sweep results, or make it return
      `null`/`501` instead of fake numbers. `sag_ratio` and `membrane_time_constant_ms`
      have no real implementation anywhere yet.

### 1.2 Sweep index substituted for injected current

`app/preprocessing.py:576-580` — when no current channel is detected:

```python
cur_pa = (
    _steady_state_current(sweeps[s, i_idx])
    if i_idx is not None
    else float(s)          # ← sweep 0 becomes "0 pA", sweep 7 becomes "7 pA"
)
```

This value flows straight into `current_pA`, the **FI curve x-axis**, and the
**rheobase** reported in the cell parameter table. A single-channel recording
therefore produces an FI curve plotted against sweep number with "pA" on the axis,
and a rheobase of e.g. "3 pA" that is really "the 4th sweep".

Nothing downstream flags this. `current_channel` is `null` in the response, but the
UI does not surface that as a warning.

- [ ] Return `current_pA: null` when `i_idx is None` and have the UI label the axis
      "sweep index", or refuse to report rheobase without a real current channel.

### 1.3 `compute_trace_details()` reads channel 0 blindly

`app/preprocessing.py:266` — `hf["sweeps_processed"][sweep_idx, 0, :]`. Hardcoded
channel `0`, while the rest of the module carefully detects the voltage channel via
`_detect_voltage_channel()`. On a recording where channel 0 is current, the returned
min/max/mean/std describe the wrong signal entirely.

- [ ] Use `_detect_voltage_channel()` here, or accept a `channel` query param.

---

## 2. Detection heuristics with hardcoded thresholds

These work on the lab's typical recordings but are unvalidated against anything else.

### 2.1 Voltage channel detection — `_detect_voltage_channel()` (`:309`)

| Constant | Value | Meaning |
|---|---|---|
| variance floor | `std < 0.5` | channel skipped as flat (`:319`) |
| plausible Vm window | `-100.0 … 0.0` mV | candidate range (`:322`) |
| ideal resting Vm | `-70.0` mV | picks the channel closest to this (`:323`) |

Falls back to channel `0` if nothing matches — silently, with no indication that
detection failed. A cell held at −55 mV still works; one at +10 mV or a recording in
volts rather than millivolts does not.

- [ ] Return a confidence/`detected: bool` so callers can distinguish "found it" from
      "gave up and used channel 0".

### 2.2 Current channel detection — `_detect_current_channel()` (`:329`)

Picks the channel whose steady-state mean varies most across sweeps, measured over
the middle 50% of samples (`0.25`–`0.75`, `:335`), with the same `std < 0.5`
variance floor (`:341`). The 25–75% window assumes the step occupies the middle of
the sweep — untrue for protocols with a late step or multiple steps.

- [ ] Derive the step window from the protocol or detect it from the signal.

### 2.3 Steady-state current — `_steady_state_current()` (`:364`)

Same hardcoded `0.25`–`0.75` middle-window assumption, applied to compute the actual
current value reported per sweep.

---

## 3. Spike and AP feature constants

### 3.1 Module-level spike detection (`:305-306`)

```python
_AP_THRESHOLD_MV = -10.0   # absolute crossing level for counting a spike
_AP_MIN_SEP_MS   = 2.0     # refractory window for de-duplicating crossings
```

A fixed absolute threshold means cells with small-amplitude APs that peak below
−10 mV register **zero spikes** — which then yields no rheobase, no AP shape
features, and a flat FI curve. Nothing distinguishes "did not fire" from
"fired below our cutoff".

- [ ] Consider a dV/dt-based detector (the machinery already exists in
      `_first_ap_features`) or a per-cell adaptive threshold.

### 3.2 `_first_ap_features()` windows (`:372`)

| Constant | Value | Line |
|---|---|---|
| `window_pre_ms` | `5.0` | `:377` |
| `window_post_ms` | `25.0` | `:378` |
| `dvdt_threshold_mv_per_ms` | `10.0` | `:379` |
| peak search window | `0.005` s after crossing | `:394` |
| threshold back-search | `0.005` s before crossing | `:405` |
| half-width search | `0.01` s after peak | `:415` |
| AHP search window | `0.001`–`0.05` s after peak | `:419-420` |

The 10 mV/ms dV/dt criterion is a common convention but is not universal, and every
window above is a fixed duration rather than being scaled to the cell's kinetics.
If the AHP extends past 50 ms, `ahp_min_mv` clips to whatever the window caught.

### 3.3 RMP measured from the first 50 ms (`:586`)

```python
rmp_mv = float(np.mean(v[: max(1, int(fs * 0.05))]))   # first 50 ms
```

Assumes every protocol has ≥50 ms of pre-step baseline. If the current step starts
earlier, RMP is contaminated by the response.

### 3.4 Input resistance heuristic (`:642-648`)

```python
sub_pts = [(p["current_pA"], p["v_min_mv"] if p["current_pA"] < 0 else p["v_max_mv"]) ...]
slope = np.polyfit(xs, ys, 1)[0]
```

Uses the sweep's **extreme** voltage (min for hyperpolarizing, max for depolarizing)
rather than a steady-state measurement, so sag and transients inflate the fit. Needs
≥2 subthreshold non-zero sweeps or returns `null`. The `* 1000.0` conversion assumes
inputs are strictly mV and pA — a recording in nA is off by 1000× with no warning.

- [ ] Measure steady-state deflection over a defined window instead of the extremum.

---

## 4. Signal processing defaults

`preprocess()` (`:119-126`):

| Parameter | Default | Note |
|---|---|---|
| `lowpass_hz` | `5000.0` | applied only if `fs > 2 × cutoff` |
| `notch_hz` | `50.0` | **50 Hz — European mains.** Wrong for 60 Hz regions |
| `apply_baseline` | `False` | deliberately off; documented as destroying absolute Vm |
| `baseline_samples` | `500` | |

Also:
- `_butter_lowpass()` filter `order = 4` (`:25`)
- `_notch_filter()` `quality = 30.0` (`:32`)
- `_baseline_correct()` window `min(500, len//10)` (`:37-39`)

None are exposed through the API — `/upload` always uses the defaults. The values
*are* recorded into the HDF5 attrs (`lowpass_hz`, `notch_hz`), so committed files at
least document what was applied.

- [ ] Make notch frequency an env var (`NOTCH_HZ`) — this is a one-line change and
      the most likely to be wrong for another lab.

---

## 5. CSV reader assumptions

`_read_csv()` (`:71`):

- **Sampling-rate fallback `1000.0` Hz** (`:87`) when the time column yields a
  non-positive median delta. Silently wrong rather than an error.
- **Units inferred from column-name substrings** (`:89-102`): checks for `ma`, `pa`,
  `mv`, `current`, `_im`, `i` — then **defaults to `"mV"`** for anything unmatched.
  Substring matching is fragile (a column named `gamma_x` matches `ma` → `mA`), and
  the silent `mV` default means an unlabeled current channel is tagged as voltage.
- Every CSV becomes exactly **1 sweep** with N channels — there is no multi-sweep CSV
  representation.

- [ ] Raise on an undeterminable sampling rate instead of assuming 1 kHz.

---

## 6. Server limits and response caps

`app/main.py`:

| Constant | Value | Line |
|---|---|---|
| `MAX_FILE_MB` | `500` (env-overridable) | `:46` |
| `max_points` (trace downsample) | `2000` | `:157`, `:204` |
| `list_storage_subdirs` `max_depth` | `3`, clamped to `5` | `:241`, `:248` |

`app/preprocessing.py`:

| Constant | Value | Line |
|---|---|---|
| `overlay_max_points` | `800` | `:548` |

Downsampling uses plain striding (`signal[::stride]`), not min/max decimation — so a
narrow spike can fall between samples and **disappear from the plot** while still
being present in the data and counted in the stats.

- [ ] Use min/max envelope decimation for the overlay so spikes survive downsampling.

---

## 7. Dead code and known-broken

- **`_executor` is never used.** `app/main.py:58` constructs a
  `ThreadPoolExecutor(max_workers=4)`; preprocessing actually runs through FastAPI's
  `BackgroundTasks`. Remove it or use it.
- **`tests/test_gate1.sh` is stale.** Posts a single `-F "file=@…"` field and reads a
  top-level `job_id`, but `/upload` now accepts a `files=` list and returns
  `{accepted, skipped}`. The script fails at step 3.
- **Job store is in-memory.** `_jobs` (`app/main.py:57`) is a plain dict — job history
  is lost on restart. Fine for now; worth noting before anyone builds on it.
- **`compute_trace_details` docstring** (`:263`) and the `notes` field both promise
  real extraction "with the Hugging Face model in Stage 2" — track that alongside
  item 1.1.

---

## Suggested order

1. **1.2** — fabricated `current_pA` silently corrupts FI curves and rheobase.
2. **1.1 / 1.3** — stop serving canned numbers; wire up what already exists.
3. **4** — notch frequency as an env var, one line.
4. **6** — min/max decimation so spikes stop vanishing from plots.
5. **7** — delete `_executor`, fix the gate-1 script.
6. **2 / 3 / 5** — the harder work: replace fixed thresholds with protocol-derived
   or adaptive values, and validate against real recordings.
