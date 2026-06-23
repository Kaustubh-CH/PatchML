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

1. **Upload** `.abf` or `.csv` recordings in the UI.
2. Files are **preprocessed**: channels auto-detected, notch + low-pass filtered, converted to HDF5 `(sweeps, channels, samples)`, plus a per-cell overview (AP count, FI curve, rheobase, input resistance, etc.).
3. **Review** each recording: overlay plot + per-sweep stats; discard bad sweeps.
4. **Save** to commit only the kept sweeps to the library, or **Discard** to drop the file.

## Where things are stored

On the NAS under `/mnt/benshalom-nas/patch_ML/`:

| Dir | Contents |
|---|---|
| `uploads/` | raw incoming files |
| `staging/` | preprocessed, pending review |
| `processed/` | final committed HDF5 library |

Paths are configurable via the `UPLOAD_DIR` / `STAGING_DIR` / `OUTPUT_DIR` env vars in `docker-compose.yml`.

## Code

- `app/main.py` — FastAPI server + REST API
- `app/preprocessing.py` — ABF/CSV → HDF5, channel detection, cell overview, commit
- `app/static/index.html` — single-page UI
