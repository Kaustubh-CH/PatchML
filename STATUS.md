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

## Stage 1 — Webserver & Data Ingestion ✅ DONE

**Goal:** Local web server accepts patch-clamp files, preprocesses them, stores results on the NAS.

**Built:**
| Component | File | Notes |
|---|---|---|
| Web frontend | served by `app/main.py` | Plain HTML + JS upload form at `http://localhost:8000/` |
| REST API | `app/main.py` | `POST /upload`, `GET /jobs`, `GET /jobs/{id}`, `GET /files`, `GET /health` |
| Preprocessing | `app/preprocessing.py` | `.abf` (via pyABF) and `.csv` ingest; baseline correction → notch filter (50 Hz) → 5 kHz low-pass; HDF5 output |
| Container image | `Dockerfile` | Python 3.12-slim + scipy/h5py/pyabf stack |
| Orchestration | `docker-compose.yml` | Pulls `ktub1999/patchml-ingestion:latest`, mounts `./data` → `/data` |
| Verification | `tests/test_gate1.sh`, `tests/make_test_csv.py` | End-to-end Gate 1 smoke test |

**Gate 1 — VERIFIED:**
- [x] Container spins up on port 8000
- [x] Test CSV uploaded via web interface
- [x] File received, preprocessed, HDF5 written to `./data/processed/` (NAS-ready)

**Operations:**
```bash
docker compose up -d        # start
docker compose stop         # stop
docker compose logs -f      # view logs
```

**Image on Docker Hub:** `ktub1999/patchml-ingestion:latest`

---

## Stage 2 — Hugging Face Model Inference ⏳ PENDING

**Goal:** Backend pulls a private HF model and runs inference on preprocessed HDF5.

**To build:**
- Hugging Face auth (env var `HF_TOKEN` or mounted token file)
- Inference module that loads model via `transformers` / `huggingface_hub`
- New endpoint `POST /infer/{job_id}` that runs predictions on the HDF5 from Stage 1
- Output: predicted voltage traces + ion-channel conductance CSV → `./data/predictions/`
- Extend image (likely a new tag `ktub1999/patchml-ingestion:stage2`) with `torch`, `transformers`, `huggingface_hub`

**Gate 2 — TODO:**
- [ ] Trigger inference on a previously preprocessed file
- [ ] Confirm authentication + download from private HF repo
- [ ] Validate predicted-trace and conductance-CSV format

---

## Stage 3 — NeuroInverter & DL4neurons Simulation ⏳ PENDING

**Goal:** Modernize DL4neurons2 to run via `docker run` instead of SLURM/Shifter, then overlay simulated vs. experimental traces.

**To build:**
- Fork/clone `roybens/DL4neurons2`
- Reverse-engineer args from `BBP_multi_exp_submit.sh` and `BBP_sbatch_exp.sh`
- Replace SLURM (`sbatch` / `srun`) + Shifter with bash loops + `docker run`
- Pass Stage 2's conductance CSV via `--param-file`
- Build a DL4neurons2 Docker image (NEURON + Python)
- Post-processing plot script: experimental trace vs. predicted NEURON trace side-by-side

**Gate 3 — TODO:**
- [ ] Modernized bash script runs locally with conductance CSV as input
- [ ] NEURON simulation completes inside Docker with no SLURM errors
- [ ] Overlay plot generated comparing experimental vs. predicted

---

## Repository Layout

```
PatchML/
├── app/
│   ├── main.py              # FastAPI server + upload UI
│   ├── preprocessing.py     # ABF/CSV → filtered HDF5
│   └── models.py            # Pydantic job models
├── tests/
│   ├── make_test_csv.py     # synthetic patch-clamp sweep
│   └── test_gate1.sh        # Gate 1 verification script
├── data/                    # mounted into container; gitignored
│   ├── uploads/             # raw incoming files
│   └── processed/           # preprocessed HDF5 output
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── implemnetaion_plan.md    # original phased plan
└── STATUS.md                # this file
```

---

## Next Step

Begin Stage 2: add HF authentication + inference endpoint, extend the Docker
image with `torch` and `transformers`, push the new tag to Docker Hub, and
verify Gate 2 against a preprocessed HDF5 from Stage 1.
