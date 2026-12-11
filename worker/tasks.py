"""Async job worker with exponential backoff retries and Dead-Letter Queue (DLQ)."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Literal

from worker.batcher import DynamicMicroBatcher


@dataclass
class InferenceJob:
    job_id: str
    features: list[float]
    priority: int = 1
    status: Literal["queued", "running", "completed", "dead_letter"] = "queued"
    attempts: int = 0
    result: dict[str, object] | None = None
    error: str | None = None


@dataclass
class WorkerPool:
    batcher: DynamicMicroBatcher = field(default_factory=DynamicMicroBatcher)
    max_retries: int = 2
    base_backoff_sec: float = 0.01
    jobs: dict[str, InferenceJob] = field(default_factory=dict)
    dlq: list[InferenceJob] = field(default_factory=list)

    def create_job(self, features: list[float], priority: int = 1) -> InferenceJob:
        job_id = uuid.uuid4().hex[:12]
        job = InferenceJob(job_id=job_id, features=features, priority=priority)
        self.jobs[job_id] = job
        return job

    async def process_job(self, job: InferenceJob) -> InferenceJob:
        job.status = "running"
        for attempt in range(1, self.max_retries + 2):
            job.attempts = attempt
            try:
                job.result = await self.batcher.submit(job.features)
                job.status = "completed"
                return job
            except Exception as exc:  # noqa: BLE001
                job.error = str(exc)
                if attempt <= self.max_retries:
                    await asyncio.sleep(self.base_backoff_sec * (2 ** (attempt - 1)))

        job.status = "dead_letter"
        self.dlq.append(job)
        return job
