import asyncio

from worker.batcher import DynamicMicroBatcher
from worker.tasks import WorkerPool


def test_malformed_payload_routes_to_dlq_after_retries() -> None:
    async def _run() -> WorkerPool:
        pool = WorkerPool(
            batcher=DynamicMicroBatcher(batch_size=4, max_wait_ms=10.0),
            max_retries=2,
            base_backoff_sec=0.002,
        )
        # Wrong feature dimension (3 instead of 16) triggers ValueError -> retries -> DLQ
        bad_job = pool.create_job(features=[1.0, 2.0, 3.0])
        await pool.process_job(bad_job)
        await pool.batcher.stop()
        return pool

    pool = asyncio.run(_run())
    assert len(pool.dlq) == 1
    assert pool.dlq[0].status == "dead_letter"
    assert pool.dlq[0].attempts == 3
