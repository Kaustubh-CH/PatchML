# PatchML

Web app to ingest patch-clamp recordings, review/clean the sweeps, and save a curated HDF5 to the lab NAS. (Stage 1 of an end-to-end pipeline → HF inference → NEURON simulation. See `STATUS.md`.)

## Run

```bash
cd /home/ktub1999/PatchML
docker compose up -d      # start
docker compose logs -f    # watch logs
docker compose stop       # stop
```

Then open **http://localhost:8000/**

> Requires the lab NAS mounted at `/mnt/benshalom-nas/patch_ML` on the host — `up` fails loudly if it isn't.

## What happens

The UI has two tabs.

**Ingest** — everything before a recording is committed:

1. **Upload** `.abf` or `.csv` recordings.
2. Files are **preprocessed**: channels auto-detected, notch + low-pass filtered, converted to HDF5 `(sweeps, channels, samples)`, plus a per-cell overview (AP count, FI curve, rheobase, input resistance, etc.).
3. **Review** each recording: overlay plot + per-sweep stats; discard bad sweeps.
4. **Save** to commit only the kept sweeps to the library, or **Discard** to drop the file.

Once saved, a recording leaves this tab entirely.

**Processed** — the committed library. Lists every HDF5 under `processed/`
**recursively**, grouped by subdirectory, with a filter box. Expanding a
recording shows the voltage-trace overlay at the top, then an editable
properties panel (metadata, filename, subdirectory) beside the read-only
computed cell parameters, then the per-sweep list. From here you can also
rename/move a recording between subdirectories, or delete it.

Overviews are fetched lazily on expand, so the tab opens fast on a slow NAS
mount no matter how large the library is.

## Where things are stored

On the NAS under `/mnt/benshalom-nas/patch_ML/`:

| Dir | Contents |
|---|---|
| `uploads/` | raw incoming files |
| `staging/` | preprocessed, pending review |
| `processed/` | final committed HDF5 library (may contain subdirectories) |

A raw upload is deleted as soon as its recording is committed **or** discarded,
and when preprocessing fails — nothing in `uploads/` is meant to be long-lived.
The header's **Clear staging & uploads** button empties `staging/` and
`uploads/`; it never touches `processed/`. Library files are deleted one at a
time from the Processed tab.

Paths are configurable via the `UPLOAD_DIR` / `STAGING_DIR` / `OUTPUT_DIR` env vars in `docker-compose.yml`.

## Code

### Layout

| File | Lines | What it does |
|---|---|---|
| `app/main.py` | ~310 | FastAPI server. All HTTP routes, config from env vars, in-memory job store. Thin — it validates input and delegates. |
| `app/preprocessing.py` | ~690 | All the real work: file readers, filtering, HDF5 writing, trace listing, ephys feature extraction, commit. |
| `app/models.py` | ~17 | Two pydantic models: `JobStatus` enum + `JobRecord`. |
| `app/static/index.html` | ~1240 | The entire frontend — HTML + CSS + vanilla JS in one file. No build step. Plotly from CDN. |
| `tests/` | — | `make_test_csv.py` generates a synthetic recording; `test_gate1.sh` is a smoke test. |

There is no framework beyond FastAPI, no database, no ORM, no bundler. Two Python files and one HTML file is the whole app.

### Start here: a 30-minute tour

Read in this order — each step builds on the last:

1. **`app/main.py` docstring + routes** (top to bottom). Every endpoint is 5–15 lines. This gives you the API surface in one pass.
2. **`preprocess()`** in `preprocessing.py:119`. This is the heart of the pipeline: read → filter → write HDF5. Follow it once end to end.
3. **`_read_csv()`** (`preprocessing.py:71`) — the simplest reader, and it defines the contract every reader must satisfy.
4. **`compute_cell_overview()`** (`preprocessing.py:547`) — the biggest function. It turns one HDF5 into everything the UI plots: per-sweep spike stats, FI curve, rheobase, input resistance, the overlay.
5. **`renderFileCard()`** (`index.html:541`) and **`renderExpandedPanel()`** (`index.html:707`) — how that JSON becomes the page.

Then run it, upload `tests/make_test_csv.py` output, and click through the UI with the browser network tab open. Matching each request to the route that served it makes the rest obvious.

### The two contracts worth memorizing

Almost every bug and every new feature touches one of these.

**1. The reader dict.** Every `_read_*()` function returns the same dict, and `preprocess()` accepts nothing else:

```python
{
  "sampling_rate_hz": float,
  "sweeps":           np.ndarray,   # (n_sweeps, n_channels, n_samples), float32
  "time_s":           np.ndarray,   # (n_samples,) — one time vector shared by all sweeps
  "channel_names":    list[str],
  "channel_units":    list[str],
  "source_format":    str,          # "ABF" | "CSV"
  "protocol":         str,
}
```

**2. The HDF5 file.** One file per recording, written by `preprocess()`, read by everything else:

```
<name>__<job8>.h5
├─ attrs: source_file, source_format, sampling_rate_hz, protocol,
│         channel_names (JSON), channel_units (JSON), lowpass_hz,
│         notch_hz, n_sweeps, n_channels
│         (+ kept_original_indices, metadata — added at commit time)
├─ time_s            (n_samples,)
├─ sweeps_raw        (n_sweeps, n_channels, n_samples)   ← unfiltered
└─ sweeps_processed  (n_sweeps, n_channels, n_samples)   ← notch + low-pass
```

A `trace_id` is just `"<h5 stem>__sweep<N>"`, parsed back by `_resolve_trace()`. That is the only ID scheme in the app.

### Request flow

```
POST /upload  →  save to UPLOAD_DIR  →  BackgroundTasks
                                          └→ _run_preprocessing()
                                               └→ preprocess() writes .h5 to STAGING_DIR
UI polls GET /jobs until status == done
UI reads GET /staging/files/{h5}/overview   (plots, per-sweep stats)
user discards bad sweeps, fills in metadata
POST /staging/files/{h5}/commit  →  commit_staged_hdf5() rewrites kept sweeps
                                     into OUTPUT_DIR/<subdir>/<name>.h5,
                                     deletes the staged file + the raw upload

Processed tab:
GET  /processed/files           →  list_library_files() — recursive, attrs only
GET  /processed/overview?path=  →  compute_cell_overview() (lazy, on expand)
GET  /processed/trace?path=&sweep=
PATCH /processed/metadata       →  rewrites the `metadata` attr in place
POST  /processed/move           →  rename / move between subdirectories
DELETE /processed?path=         →  delete one recording
```

**How files are addressed.** Staging is flat, so a staged file is named by its
bare filename in the URL path. The library is browsed recursively, so a
committed file is named by its path *relative to* `OUTPUT_DIR`
(`paula/2025_11/cell1.h5`), passed as a `path` **query parameter** — a path
segment would mangle the slashes. Every such path goes through `_safe_rel_h5()`,
which rejects traversal, absolute paths, and non-`.h5` suffixes.

The older `/files` and `/traces/{id}/*` routes still exist for API compatibility
but are **non-recursive**, so they do not see anything saved into a
subdirectory. The UI no longer uses them.

### Dev loop

`docker-compose.yml` bind-mounts `./app` into the container, so you edit files on the host:

```bash
# Python change (main.py / preprocessing.py) — uvicorn runs without --reload
docker compose restart patchml-ingestion

# Frontend change (index.html) — no restart, just hard-refresh the browser
```

To run outside Docker:

```bash
pip install -r requirements.txt
UPLOAD_DIR=./data/uploads STAGING_DIR=./data/staging OUTPUT_DIR=./data/processed \
  uvicorn app.main:app --reload --port 8000
```

That needs no NAS mount, which makes it the fastest way to iterate on preprocessing.

Generate test data without any real recordings:

```bash
python3 tests/make_test_csv.py /tmp/test.csv   # 20 kHz, 0.5 s, one AP at 0.25 s
```

### Common changes

**Add a file format.** Write `_read_<fmt>()` returning the reader dict above, add a branch in `preprocess()`, add the extension to `ALLOWED_EXTENSIONS` in `main.py`, and to both the `accept=` attribute and the `uploadFiles()` check in `index.html`. Four places — miss the frontend ones and the file is silently rejected before it ever reaches the server.

**Add a per-sweep or per-cell metric.** Compute it in the sweep loop of `compute_cell_overview()` and add it to the `per_sweep` dict (or to `parameters` for cell-wide values). Then render it in `renderSweepStatsRows()` / `renderCellParamsRows()` in `index.html`. No schema to migrate — the overview is computed fresh on every request.

**Add an endpoint.** Put the route in `main.py`, the logic in `preprocessing.py`. Routes that touch stored data should take a directory argument so they work for both staging and library.

### Gotchas

- **Raw vs processed.** `load_trace_arrays()` and `compute_cell_overview()` read `sweeps_raw` on purpose — filtering shifts absolute membrane potential, and RMP/threshold numbers must stay true. `use_processed=True` is opt-in. Don't "fix" this.
- **Baseline correction is off by default** (`apply_baseline=False`) for the same reason.
- **Channels are detected from the data, not the labels.** `_detect_voltage_channel()` looks for a channel whose mean sits near −70 mV; `_detect_current_channel()` picks the one whose steady-state varies most across sweeps. ABF channel names in the wild are too unreliable to trust.
- **Jobs live in memory.** `_jobs` is a plain dict — restart the container and the job list is empty. The HDF5 files on disk are the real state.
- **Commit is destructive.** `commit_staged_hdf5()` deletes both the staged file and the original raw upload once it succeeds.
- **The library listing is recursive; the legacy one is not.** `list_library_files()` uses `rglob`, `list_traces()` / `GET /files` use a flat `glob`. Anything new that touches the library should use the recursive path or it will silently miss files saved into subdirectories.
- **`tests/test_gate1.sh` is stale.** It posts a single `file=` field and expects a top-level `job_id`, but `/upload` now takes a `files=` list and returns `{accepted, skipped}`. Fix it before trusting it as a smoke test.
- **Subdirectory input is user-controlled** and sanitized by `_safe_subdir()`. Keep any new path-taking parameter behind it.
