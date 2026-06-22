# PatchML — Project Status

End-to-end ML pipeline that ingests patch-clamp recordings, runs Hugging Face
models to predict ion-channel conductances, and validates them with NEURON
simulations (DL4neurons2). Everything runs on a normal lab server via Docker —
no SLURM, no NERSC.

---

## Overall Architecture

```
 ┌──────────────────┐    ┌──────────────────┐    ┌────────────────────┐
 │ Stage 1          │    │ Stage 2          │    │ Stage 3            │
 │ Ingestion + Web  │───▶│ HF Model         │───▶│ NEURON Simulation  │
 │ FastAPI + Docker │    │ Inference        │    │ DL4neurons2 Docker │
 └────────┬─────────┘    └────────┬─────────┘    └─────────┬──────────┘
          │                       │                        │
          ▼                       ▼                        ▼
   raw + preprocessed       predicted voltage      simulated voltage
     HDF5 on NAS         traces & conductance CSV   traces + overlay plots
```

---

## Stage 1 — Webserver, Ingestion & Visualisation ✅ DONE

**Goal:** Local web server that accepts patch-clamp files, lets the user
review and clean the sweeps, then stores the curated result on the NAS.

### What's built

**Backend (`app/`)**
| Component | File | Notes |
|---|---|---|
| FastAPI server | `app/main.py` | Serves the UI + REST API at `http://localhost:8000/` |
| Preprocessing | `app/preprocessing.py` | `.abf` (pyABF) + `.csv` ingest; notch + low-pass filter; HDF5 output as `(n_sweeps, n_channels, n_samples)` |
| Channel auto-detect | `app/preprocessing.py` | Data-driven: voltage = grand mean in `[-100, 0]` mV; current = channel with largest across-sweep variability (ABF unit labels are unreliable) |
| Cell-overview features | `app/preprocessing.py` | Per-sweep AP count + spike times + ISI + steady-state current + RMP/Vmin/Vmax; cell-wide FI curve, rheobase, input resistance, AP threshold/amplitude/half-width, AHP |
| Staging → commit flow | `app/preprocessing.py` `commit_staged_hdf5()` | Rewrites a staged HDF5 keeping only the sweep indices the user selected |
| Job model | `app/models.py` | Pydantic JobRecord + JobStatus |

**REST API**
- `POST /upload` — multi-file upload, lands files in `/data/staging/`
- `GET /jobs`, `GET /jobs/{id}` — preprocessing job status
- `GET /files`, `GET /files/{h5}/overview` — saved (committed) files
- `GET /traces`, `GET /traces/{id}/data`, `GET /traces/{id}/details` — saved sweep data
- `GET /staging/files`, `GET /staging/files/{h5}/overview`, `GET /staging/traces/{id}/data` — pending-review files
- `POST /staging/files/{h5}/commit` — save with `{keep_sweeps:[…]}`
- `DELETE /staging/files/{h5}`, `DELETE /staging`, `DELETE /traces` — cleanup
- `GET /health`

**Frontend (`app/static/index.html`)**
- Single-page UI: upload card + one card per recording (staged or saved)
- Per-file **overlay plot at the top** showing all currently-kept sweeps
- Vertical sweep list below; each row has a per-sweep discard (✕) / restore (↺)
  button (staged files only)
- Click a sweep → inline accordion expand with a STAT3-style cell overview
  (matching `Ghyazdani/STAT3 src/single_cell_overview_plotter.py`):
  selected-sweep trace, cell parameter table, all-sweeps overlay, FI curve,
  ISI plot, channel selector
- Discard from the expanded panel too; the row, top overlay, and `Save (N of M)`
  count update live
- **Save** commits the filtered HDF5 to the library; **Discard file** deletes
  the staged HDF5 without saving

**Container & ops**
- `Dockerfile`: Python 3.12-slim + scipy/h5py/pyabf
- `docker-compose.yml`: pulls `ktub1999/patchml-ingestion:latest`, mounts
  `./data` → `/data` (uploads + staging + processed)
- `data/uploads/`, `data/staging/`, `data/processed/` all gitignored

### Gate 1 — VERIFIED
- [x] Container spins up on port 8000
- [x] Single + multi-file uploads accepted
- [x] Files preprocessed and land in `/data/staging/`
- [x] UI shows overlay + per-sweep discard + STAT3 overview
- [x] Save commits only the kept sweeps to `/data/processed/`
- [x] Discard removes a staged file without writing the library
- [x] Channels auto-detected correctly on a 4-channel ABF where label units
      are mis-set (verified on `temp_patch_data_paula/25n02000.abf`)

### Operations
```bash
cd /home/ktub1999/PatchML
docker compose up -d        # start
docker compose stop         # stop
docker compose logs -f      # tail logs
docker compose restart      # restart after a rebuild
```

**Image on Docker Hub:** `ktub1999/patchml-ingestion:latest`

### Stage 1 — Still open
- [ ] Push the latest image with the staging/discard UI and STAT3 overview
      (the published tag still only has the original upload form)
- [ ] Replace the in-memory `_jobs` dict with persistence so job history
      survives a container restart
- [ ] Authentication / per-user upload directories (currently anyone on the
      LAN can upload) — needed before the NAS goes live on a shared network
- [ ] Real Sag (mV) computation (currently `None`)
- [ ] Per-recording metadata sidecar (subject, condition, electrode info)
- [ ] Surface preprocessing parameters (notch frequency, lowpass cutoff) in
      the upload form instead of relying on the defaults
- [ ] Unit + integration tests for `compute_cell_overview` and
      `commit_staged_hdf5`

---

## Stage 2 — Hugging Face Model Inference ⏳ NOT STARTED

**Goal:** Backend pulls a private HF model and runs inference on a saved HDF5
to predict voltage traces + ion-channel conductances.

### To build
- HF authentication (env var `HF_TOKEN` or mounted token file)
- Inference module that loads the model via `transformers` / `huggingface_hub`
- New endpoint `POST /infer/{h5_filename}` that runs predictions on a saved
  file from Stage 1
- Output: predicted voltage traces + ion-channel conductance CSV in
  `/data/predictions/`
- Extend the Docker image (probably a new tag
  `ktub1999/patchml-ingestion:stage2`) with `torch`, `transformers`,
  `huggingface_hub` — this is the layer that will dominate image size, so
  consider a multi-stage build with a CPU-only torch wheel
- UI: an "Infer" button on each saved file card; a `Predictions` tab in the
  expanded panel showing the predicted trace overlaid on the experimental one

### Gate 2 — TODO
- [ ] Trigger inference on a saved HDF5 from Stage 1
- [ ] Confirm authentication + download from the private HF repo works
- [ ] Validate predicted-trace and conductance-CSV format
- [ ] Stress-test on the largest expected recording size

---

## Stage 3 — NeuroInverter & DL4neurons Simulation ⏳ NOT STARTED

**Goal:** Modernize `roybens/DL4neurons2` (currently SLURM + Shifter) to run
via `docker run` on the lab server, then overlay simulated vs. experimental
traces.

### To build
- Fork/clone `roybens/DL4neurons2`
- Reverse-engineer args from `BBP_multi_exp_submit.sh` and `BBP_sbatch_exp.sh`
- Replace SLURM (`sbatch` / `srun`) + Shifter with bash loops + `docker run`
- Pass Stage 2's conductance CSV via `--param-file`
- Build a DL4neurons2 Docker image (NEURON + Python)
- Post-processing plot script: experimental trace vs. NEURON-simulated trace
  side-by-side, returned via the web UI

### Gate 3 — TODO
- [ ] Modernized bash script runs locally with conductance CSV as input
- [ ] NEURON simulation completes inside Docker with no SLURM errors
- [ ] Overlay plot generated comparing experimental vs. predicted

---

## Repository Layout

```
PatchML/
├── app/
│   ├── main.py              # FastAPI server + REST endpoints
│   ├── preprocessing.py     # ABF/CSV → HDF5, channel detection, cell overview, commit
│   ├── models.py            # JobRecord + JobStatus
│   └── static/
│       └── index.html       # Single-page UI (vanilla JS + Plotly)
├── tests/
│   ├── make_test_csv.py     # synthetic patch-clamp sweep
│   └── test_gate1.sh        # Gate 1 verification script
├── data/                    # mounted into container; all gitignored
│   ├── uploads/             # raw incoming files
│   ├── staging/             # preprocessed but pending review
│   └── processed/           # final committed HDF5 library
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── implemnetaion_plan.md    # original phased plan
└── STATUS.md                # this file
```

---

## Immediate next step

Push the current image to Docker Hub so the published `:latest` tag reflects
the staging + discard UI and the STAT3-style overview, then start Stage 2:
HF auth + inference endpoint, extend the Docker image with `torch` and
`transformers`, verify Gate 2 against a saved HDF5 from Stage 1.

```bash
docker push ktub1999/patchml-ingestion:latest
```
