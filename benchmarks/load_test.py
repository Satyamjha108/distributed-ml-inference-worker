"""Load test: 500 concurrent requests — Sequential vs Dynamic Micro-Batched Worker Pool."""

from __future__ import annotations

import asyncio
import json
import resource
import time
from pathlib import Path

from worker.batcher import DynamicMicroBatcher
from worker.model_runner import QuantizedModelRunner


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int((p / 100.0) * len(ordered))))
    return round(ordered[idx], 3)


async def run_load_test(n_requests: int = 500) -> dict[str, object]:
    runner = QuantizedModelRunner(input_dim=16)
    features = [0.2] * 16

    # 1. Single-Item Sequential Inference (simulated 0.5ms per-call RPC/IPC overhead)
    seq_latencies: list[float] = []
    t_seq0 = time.perf_counter()
    for _ in range(n_requests):
        t0 = time.perf_counter()
        _ = runner.predict_batch([features])
        await asyncio.sleep(0.0005)
        seq_latencies.append((time.perf_counter() - t0) * 1000.0)
    seq_total_s = time.perf_counter() - t_seq0

    # 2. Dynamic Micro-Batched Worker Pool (batch_size=16, max_wait_ms=25)
    batcher = DynamicMicroBatcher(runner=runner, batch_size=16, max_wait_ms=25.0)
    batch_latencies: list[float] = []

    async def _one_req() -> None:
        t0 = time.perf_counter()
        _ = await batcher.submit(features)
        batch_latencies.append((time.perf_counter() - t0) * 1000.0)

    t_batch0 = time.perf_counter()
    await asyncio.gather(*(_one_req() for _ in range(n_requests)))
    batch_total_s = time.perf_counter() - t_batch0
    batch_stats = batcher.stats()
    await batcher.stop()

    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mem_mb = round(rss_bytes / (1024 * 1024), 2)

    summary = {
        "concurrent_requests": n_requests,
        "sequential": {
            "throughput_rps": round(n_requests / seq_total_s, 1),
            "p50_ms": _percentile(seq_latencies, 50),
            "p95_ms": _percentile(seq_latencies, 95),
            "p99_ms": _percentile(seq_latencies, 99),
        },
        "micro_batched": {
            "throughput_rps": round(n_requests / batch_total_s, 1),
            "p50_ms": _percentile(batch_latencies, 50),
            "p95_ms": _percentile(batch_latencies, 95),
            "p99_ms": _percentile(batch_latencies, 99),
            "avg_batch_size": batch_stats["avg_batch_size"],
        },
        "peak_worker_memory_mb": peak_mem_mb,
    }

    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_load_test(500)), indent=2))
