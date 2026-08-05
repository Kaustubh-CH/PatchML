"""
PatchML Stage 1 — Web server for patch clamp data ingestion, preprocessing,
and visualization.

Endpoints:
  GET    /                        — Browser UI
  POST   /upload                  — Upload one or more .abf / .csv files
  GET    /jobs                    — List all jobs
  GET    /jobs/{id}               — Single job status

  Staging — uploads awaiting review, shown on the Ingest tab:
  GET    /staging/files           — Staged HDF5 filenames
  GET    /staging/files/{h5}/overview  — Cell overview for one staged recording
  GET    /staging/traces/{id}/data     — Sweep arrays (downsampled)
  POST   /staging/files/{h5}/commit    — Commit kept sweeps to the library
  DELETE /staging/files/{h5}      — Discard a staged file + its raw upload
  DELETE /traces                  — Reset the ingest workspace (staging + uploads)

  Processed library — committed recordings, shown on the Processed tab.
  Browsed recursively; files are addressed by `path` relative to OUTPUT_DIR:
  GET    /processed/files         — Every committed HDF5, with metadata
  GET    /processed/overview      — Cell overview for one library file
  GET    /processed/trace         — Sweep arrays for one library file
  PATCH  /processed/metadata      — Edit a library file's metadata attrs
  POST   /processed/move          — Rename / move within the library
  DELETE /processed               — Delete one library file

  GET    /health                  — Liveness probe

Legacy, non-recursive, kept for API compatibility: /files, /traces/{id}/*.
"""

import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import BackgroundTasks, Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.models import JobRecord, JobStatus
from app.preprocessing import (
    commit_staged_hdf5,
    compute_cell_overview,
    compute_trace_details,
    delete_h5,
    discard_staged,
    list_library_files,
    list_traces,
    load_sweep_arrays,
    load_trace_arrays,
    move_h5,
    preprocess,
    update_h5_metadata,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/data/uploads"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/data/processed"))
STAGING_DIR = Path(os.getenv("STAGING_DIR", "/data/staging"))
ALLOWED_EXTENSIONS = {".abf", ".csv"}
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "500"))
STATIC_DIR = Path(__file__).parent / "static"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STAGING_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# App + in-memory job store
# --------------------------------------------------------------------------- #
app = FastAPI(title="PatchML Ingestion API", version="1.1.0")
_jobs: dict[str, JobRecord] = {}
_executor = ThreadPoolExecutor(max_workers=4)


# --------------------------------------------------------------------------- #
# Background preprocessing task
# --------------------------------------------------------------------------- #
def _run_preprocessing(job_id: str, raw_path: Path) -> None:
    job = _jobs[job_id]
    job.status = JobStatus.processing
    try:
        # Land in STAGING — user reviews and commits to OUTPUT_DIR via /staging/commit
        out_path = preprocess(raw_path, STAGING_DIR)
        job.status = JobStatus.done
        job.output_path = str(out_path)
        logger.info("Job %s staged → %s", job_id, out_path)
    except Exception as exc:
        job.status = JobStatus.failed
        job.error = str(exc)
        logger.exception("Job %s failed", job_id)
        # Nothing will ever consume this upload — drop it rather than leaking
        # a full-size .abf into uploads/ for every failed job.
        try:
            raw_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove raw upload for failed job %s", job_id)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/")
async def root():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/upload", status_code=202)
async def upload_files(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
):
    if not files:
        raise HTTPException(status_code=422, detail="No files uploaded.")

    accepted: list[JobRecord] = []
    skipped: list[dict] = []

    for f in files:
        suffix = Path(f.filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            skipped.append({"filename": f.filename, "reason": f"unsupported type {suffix!r}"})
            continue

        content = await f.read()
        if len(content) > MAX_FILE_MB * 1024 * 1024:
            skipped.append({"filename": f.filename, "reason": f"exceeds {MAX_FILE_MB} MB"})
            continue

        job_id = uuid.uuid4().hex[:12]
        safe_name = f"{job_id}_{f.filename}"
        raw_path = UPLOAD_DIR / safe_name
        raw_path.write_bytes(content)

        record = JobRecord(
            job_id=job_id,
            original_filename=f.filename,
            status=JobStatus.pending,
        )
        _jobs[job_id] = record
        background_tasks.add_task(_run_preprocessing, job_id, raw_path)
        accepted.append(record)
        logger.info("Accepted job %s for file %s", job_id, f.filename)

    return {
        "accepted": [r.model_dump() for r in accepted],
        "skipped": skipped,
    }


@app.get("/jobs", response_model=list[JobRecord])
async def list_jobs():
    return list(_jobs.values())


@app.get("/jobs/{job_id}", response_model=JobRecord)
async def get_job(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return _jobs[job_id]


@app.get("/files")
async def list_files():
    files = sorted(OUTPUT_DIR.glob("*.h5"))
    return JSONResponse(
        content={"output_dir": str(OUTPUT_DIR), "files": [f.name for f in files]}
    )


@app.get("/traces")
async def get_traces():
    return {"traces": list_traces(OUTPUT_DIR)}


@app.get("/traces/{trace_id}/data")
async def get_trace_data(trace_id: str, max_points: int = 2000, channel: int = 0):
    try:
        return load_trace_arrays(OUTPUT_DIR, trace_id, max_points=max_points, channel=channel)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/traces/{trace_id}/details")
async def get_trace_details(trace_id: str):
    try:
        return compute_trace_details(OUTPUT_DIR, trace_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/files/{h5_filename}/overview")
async def get_cell_overview(h5_filename: str):
    try:
        return compute_cell_overview(OUTPUT_DIR, h5_filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# --------------------------------------------------------------------------- #
# Staging — newly uploaded files awaiting review/commit
# --------------------------------------------------------------------------- #

@app.get("/staging/files")
async def staging_files():
    files = sorted(STAGING_DIR.glob("*.h5"))
    return {"staging_dir": str(STAGING_DIR), "files": [f.name for f in files]}


@app.get("/staging/traces")
async def staging_traces():
    return {"traces": list_traces(STAGING_DIR)}


@app.get("/staging/files/{h5_filename}/overview")
async def staging_overview(h5_filename: str):
    try:
        return compute_cell_overview(STAGING_DIR, h5_filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/staging/traces/{trace_id}/data")
async def staging_trace_data(trace_id: str, max_points: int = 2000, channel: int = 0):
    try:
        return load_trace_arrays(STAGING_DIR, trace_id, max_points=max_points, channel=channel)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/staging/files/{h5_filename}/commit")
async def staging_commit(h5_filename: str, body: dict = Body(...)):
    keep = body.get("keep_sweeps")
    if not isinstance(keep, list) or not keep:
        raise HTTPException(status_code=422, detail="Body must include non-empty 'keep_sweeps' list.")
    output_filename = body.get("output_filename")
    subdirectory = body.get("subdirectory")
    metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else None
    src = STAGING_DIR / h5_filename
    try:
        committed = commit_staged_hdf5(
            src, OUTPUT_DIR, keep,
            output_filename=output_filename,
            metadata=metadata,
            upload_dir=UPLOAD_DIR,
            subdirectory=subdirectory,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    src.unlink(missing_ok=True)
    return {
        "committed_file": str(committed.relative_to(OUTPUT_DIR)),
        "storage_dir": str(OUTPUT_DIR),
        "kept_sweeps": len(set(keep)),
    }


@app.get("/storage/subdirs")
async def list_storage_subdirs(max_depth: int = 3):
    """List existing subdirectories under OUTPUT_DIR so the UI can offer
    quick-pick chips. Capped depth keeps the scan cheap on slow NAS mounts."""
    results: list[str] = []
    if not OUTPUT_DIR.exists():
        return {"output_dir": str(OUTPUT_DIR), "subdirs": results}
    base = OUTPUT_DIR.resolve()
    max_depth = max(1, min(int(max_depth), 5))
    for path in OUTPUT_DIR.rglob("*"):
        if not path.is_dir():
            continue
        try:
            rel = path.resolve().relative_to(base)
        except ValueError:
            continue
        if len(rel.parts) > max_depth:
            continue
        results.append(str(rel))
    results.sort()
    return {"output_dir": str(OUTPUT_DIR), "subdirs": results}


@app.get("/config")
async def get_config():
    """Expose default paths so the UI can show where files will land."""
    return {
        "upload_dir": str(UPLOAD_DIR),
        "staging_dir": str(STAGING_DIR),
        "output_dir": str(OUTPUT_DIR),
    }


@app.delete("/staging/files/{h5_filename}")
async def staging_discard(h5_filename: str):
    """Discard a staged recording — and the raw upload behind it."""
    return discard_staged(STAGING_DIR, h5_filename, upload_dir=UPLOAD_DIR)


@app.delete("/staging")
async def staging_clear():
    """Clear the staging workspace: every staged HDF5 plus its raw upload."""
    removed, removed_uploads = [], []
    for p in sorted(STAGING_DIR.glob("*.h5")):
        result = discard_staged(STAGING_DIR, p.name, upload_dir=UPLOAD_DIR)
        removed.append(result["discarded"])
        if result["removed_upload"]:
            removed_uploads.append(result["removed_upload"])
    return {"removed": removed, "removed_uploads": removed_uploads}


@app.delete("/traces")
async def clear_workspace():
    """
    Reset the ingest workspace: every staged HDF5, every raw upload, and the
    in-memory job list.

    Deliberately does NOT touch OUTPUT_DIR — the committed library is managed
    per-file from the Processed tab. (It previously deleted top-level library
    files too, which was both surprising for a button on the ingest page and
    inconsistent, since it skipped anything saved into a subdirectory.)
    """
    removed, removed_uploads = [], []
    for p in sorted(STAGING_DIR.glob("*.h5")):
        result = discard_staged(STAGING_DIR, p.name, upload_dir=UPLOAD_DIR)
        removed.append(result["discarded"])
        if result["removed_upload"]:
            removed_uploads.append(result["removed_upload"])

    # Sweep up orphans: uploads whose staged file was already gone (failed or
    # previously-discarded jobs from before this cleanup existed).
    for p in sorted(UPLOAD_DIR.glob("*")):
        if not p.is_file():
            continue
        try:
            p.unlink()
            removed_uploads.append(p.name)
        except OSError as exc:
            logger.warning("Failed to remove %s: %s", p, exc)

    _jobs.clear()
    return {"removed": removed, "removed_uploads": removed_uploads}


# --------------------------------------------------------------------------- #
# Processed library — committed recordings, browsed recursively.
# A file is addressed by its path relative to OUTPUT_DIR, passed as a `path`
# query parameter (not a path segment, so subdirectory slashes stay literal).
# --------------------------------------------------------------------------- #

@app.get("/processed/files")
async def processed_files():
    return {"output_dir": str(OUTPUT_DIR), "files": list_library_files(OUTPUT_DIR)}


@app.get("/processed/overview")
async def processed_overview(path: str):
    try:
        return compute_cell_overview(OUTPUT_DIR, path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/processed/trace")
async def processed_trace(path: str, sweep: int, channel: int = 0, max_points: int = 2000):
    try:
        return load_sweep_arrays(OUTPUT_DIR, path, sweep,
                                 max_points=max_points, channel=channel)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.patch("/processed/metadata")
async def processed_update_metadata(body: dict = Body(...)):
    path = body.get("path")
    metadata = body.get("metadata")
    if not isinstance(metadata, dict):
        raise HTTPException(status_code=422, detail="Body must include a 'metadata' object.")
    try:
        saved = update_h5_metadata(OUTPUT_DIR, path, metadata)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"path": path, "metadata": saved}


@app.post("/processed/move")
async def processed_move(body: dict = Body(...)):
    """Rename and/or move a committed file. `subdirectory` omitted = stay put."""
    path = body.get("path")
    filename = body.get("filename")
    subdirectory = body.get("subdirectory", None)
    try:
        dst = move_h5(OUTPUT_DIR, path,
                      new_filename=filename,
                      new_subdirectory=subdirectory)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"path": str(dst.relative_to(OUTPUT_DIR))}


@app.delete("/processed")
async def processed_delete(path: str):
    try:
        removed = delete_h5(OUTPUT_DIR, path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"deleted": removed}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "upload_dir": str(UPLOAD_DIR),
        "staging_dir": str(STAGING_DIR),
        "output_dir": str(OUTPUT_DIR),
    }
