import asyncio

from worker.batcher import DynamicMicroBatcher


def test_dynamic_micro_batcher_groups_concurrent_requests() -> None:
    async def _run() -> dict[str, object]:
        batcher = DynamicMicroBatcher(batch_size=16, max_wait_ms=25.0)
        features = [0.1] * 16
        results = await asyncio.gather(*(batcher.submit(features) for _ in range(16)))
        await batcher.stop()
        assert len(results) == 16
        assert all("predicted_class" in r for r in results)
        return batcher.stats()

    stats = asyncio.run(_run())
    assert stats["items_processed"] == 16
    assert stats["batches_executed"] <= 4
