"""Dynamic micro-batching accumulator (batch_size=16, max_wait_ms=25)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from worker.model_runner import QuantizedModelRunner


@dataclass
class _PendingItem:
    features: list[float]
    future: asyncio.Future[dict[str, object]]


class DynamicMicroBatcher:
    """Groups concurrent inference requests up to batch_size or max_wait_ms."""

    def __init__(
        self,
        runner: QuantizedModelRunner | None = None,
        batch_size: int = 16,
        max_wait_ms: float = 25.0,
    ) -> None:
        self.runner = runner or QuantizedModelRunner()
        self.batch_size = batch_size
        self.max_wait_sec = max_wait_ms / 1000.0
        self._queue: asyncio.Queue[_PendingItem] = asyncio.Queue()
        self._loop_task: asyncio.Task[None] | None = None
        self.batches_executed: int = 0
        self.items_processed: int = 0

    def ensure_started(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._batch_loop())

    async def stop(self) -> None:
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        self._loop_task = None

    async def submit(self, features: list[float]) -> dict[str, object]:
        self.ensure_started()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, object]] = loop.create_future()
        await self._queue.put(_PendingItem(features=features, future=fut))
        return await fut

    async def _batch_loop(self) -> None:
        while True:
            first = await self._queue.get()
            batch: list[_PendingItem] = [first]
            deadline = asyncio.get_running_loop().time() + self.max_wait_sec

            while len(batch) < self.batch_size:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(nxt)
                except TimeoutError:
                    break

            self._dispatch_batch(batch)

    def _dispatch_batch(self, batch: list[_PendingItem]) -> None:
        self.batches_executed += 1
        self.items_processed += len(batch)
        try:
            preds = self.runner.predict_batch([item.features for item in batch])
            for item, pred in zip(batch, preds):
                if not item.future.done():
                    item.future.set_result(pred)
        except Exception as exc:  # noqa: BLE001
            # Isolate malformed payload: retry items individually so valid items still succeed
            for item in batch:
                if item.future.done():
                    continue
                try:
                    single = self.runner.predict_batch([item.features])[0]
                    item.future.set_result(single)
                except Exception as item_exc:  # noqa: BLE001
                    item.future.set_exception(item_exc if isinstance(item_exc, Exception) else exc)

    def stats(self) -> dict[str, Any]:
        avg_batch = round(self.items_processed / self.batches_executed, 2) if self.batches_executed else 0.0
        return {
            "batches_executed": self.batches_executed,
            "items_processed": self.items_processed,
            "avg_batch_size": avg_batch,
        }
