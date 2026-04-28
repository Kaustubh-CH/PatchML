"""
PatchML Stage 1 — Web server for patch clamp data ingestion and preprocessing.

Endpoints:
  GET  /            — Browser upload UI
  POST /upload      — Accept .abf / .csv file, preprocess, store to output dir
  GET  /jobs        — List all jobs
  GET  /jobs/{id}   — Single job status
  GET  /files       — List processed HDF5 files in the output directory
"""

import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from app.models import JobRecord, JobStatus
from app.preprocessing import preprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Configuration (overridable via env vars)
# --------------------------------------------------------------------------- #
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/data/uploads"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/data/processed"))
ALLOWED_EXTENSIONS = {".abf", ".csv"}
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "500"))

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# App + in-memory job store
# --------------------------------------------------------------------------- #
app = FastAPI(title="PatchML Ingestion API", version="1.0.0")
_jobs: dict[str, JobRecord] = {}
_executor = ThreadPoolExecutor(max_workers=4)


# --------------------------------------------------------------------------- #
# Background preprocessing task
# --------------------------------------------------------------------------- #
def _run_preprocessing(job_id: str, raw_path: Path) -> None:
    job = _jobs[job_id]
    job.status = JobStatus.processing
    try:
        out_path = preprocess(raw_path, OUTPUT_DIR)
        job.status = JobStatus.done
        job.output_path = str(out_path)
        logger.info("Job %s finished → %s", job_id, out_path)
    except Exception as exc:
        job.status = JobStatus.failed
        job.error = str(exc)
        logger.exception("Job %s failed", job_id)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/", response_class=HTMLResponse)
async def upload_ui():
    html = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>PatchML — Data Upload</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 720px; margin: 60px auto; background: #f5f5f5; }
    h1   { color: #2c3e50; }
    .card{ background: white; padding: 32px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,.1); }
    input[type=file]{ margin: 16px 0; }
    button{ background: #2980b9; color: white; border: none; padding: 10px 24px;
            border-radius: 4px; cursor: pointer; font-size: 1rem; }
    button:hover{ background: #1a6fa0; }
    #result{ margin-top: 20px; padding: 12px; border-radius: 4px; display:none; }
    .ok  { background:#d4edda; color:#155724; }
    .err { background:#f8d7da; color:#721c24; }
    pre  { white-space: pre-wrap; word-break: break-all; }
    a    { color: #2980b9; }
  </style>
</head>
<body>
<div class="card">
  <h1>PatchML — Patch Clamp Data Ingestion</h1>
  <p>Upload an <strong>.abf</strong> (Axon Binary Format) or <strong>.csv</strong> file to preprocess and store it.</p>
  <form id="uploadForm" enctype="multipart/form-data">
    <input type="file" name="file" id="fileInput" accept=".abf,.csv" required/>
    <br/>
    <button type="submit">Upload &amp; Preprocess</button>
  </form>
  <div id="result"></div>
  <hr/>
  <p><a href="/jobs">View all jobs</a> &nbsp;|&nbsp; <a href="/files">List processed files</a> &nbsp;|&nbsp; <a href="/docs">API docs</a></p>
</div>
<script>
document.getElementById('uploadForm').addEventListener('submit', async e => {
  e.preventDefault();
  const fd   = new FormData(e.target);
  const res  = document.getElementById('result');
  res.style.display = 'none';
  try {
    const r   = await fetch('/upload', { method: 'POST', body: fd });
    const j   = await r.json();
    res.className = r.ok ? 'ok' : 'err';
    res.innerHTML = '<pre>' + JSON.stringify(j, null, 2) + '</pre>';
  } catch(err) {
    res.className = 'err';
    res.innerHTML = '<pre>' + err + '</pre>';
  }
  res.style.display = 'block';
});
</script>
</body>
</html>
"""
    return HTMLResponse(content=html)


@app.post("/upload", response_model=JobRecord, status_code=202)
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{suffix}'. Accepted: {sorted(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()
    if len(content) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_FILE_MB} MB limit.")

    job_id = uuid.uuid4().hex[:12]
    safe_name = f"{job_id}_{file.filename}"
    raw_path = UPLOAD_DIR / safe_name
    raw_path.write_bytes(content)

    record = JobRecord(
        job_id=job_id,
        original_filename=file.filename,
        status=JobStatus.pending,
    )
    _jobs[job_id] = record

    background_tasks.add_task(_run_preprocessing, job_id, raw_path)
    logger.info("Accepted job %s for file %s", job_id, file.filename)
    return record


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


@app.get("/health")
async def health():
    return {"status": "ok", "upload_dir": str(UPLOAD_DIR), "output_dir": str(OUTPUT_DIR)}
