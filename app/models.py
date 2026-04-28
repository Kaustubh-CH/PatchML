from enum import Enum
from pydantic import BaseModel


class JobStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    done = "done"
    failed = "failed"


class JobRecord(BaseModel):
    job_id: str
    original_filename: str
    status: JobStatus
    output_path: str | None = None
    error: str | None = None
