"""FastAPI async job submission, status polling, and rate-limiting API."""

from __future__ import annotations

import time
from collections import deque

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from worker.tasks import WorkerPool

app = FastAPI(
    title="Distributed ML Inference Worker",
    version="0.1.0",
    description="High-throughput async ML inference with dynamic micro-batching & DLQ.",
)

pool = WorkerPool()
_rate_window: deque[float] = deque()
RATE_LIMIT_PER_SEC = 500


class JobSubmitRequest(BaseModel):
    features: list[float] = Field(..., min_length=1)
    priority: int = Field(default=1, ge=1, le=10)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next: object) -> Response:
    now = time.monotonic()
    while _rate_window and now - _rate_window[0] > 1.0:
        _rate_window.popleft()
    if len(_rate_window) >= RATE_LIMIT_PER_SEC:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    _rate_window.append(now)
    return await call_next(request)  # type: ignore[operator]


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "backend": pool.batcher.runner.backend,
        "dlq_size": len(pool.dlq),
        "batcher": pool.batcher.stats(),
    }


@app.post("/jobs", status_code=202)
async def submit_job(payload: JobSubmitRequest, background_tasks: BackgroundTasks) -> dict[str, object]:
    job = pool.create_job(features=payload.features, priority=payload.priority)
    background_tasks.add_task(pool.process_job, job)
    return {"job_id": job.job_id, "status": job.status}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = pool.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.job_id,
        "status": job.status,
        "attempts": job.attempts,
        "result": job.result,
        "error": job.error,
    }
