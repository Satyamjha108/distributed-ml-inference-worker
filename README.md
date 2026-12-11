# Distributed ML Inference Worker

A high-throughput **Asynchronous ML Inference & Dynamic Micro-Batching System** built with **FastAPI**, **ONNX Runtime / NumPy**, **Redis**, exponential-backoff retries, **Dead-Letter Queue (DLQ)** recovery, and rate-limiting middleware.

---

## System Architecture

```mermaid
flowchart LR
    C[Client POST /jobs] --> RL[Rate Limiter Middleware]
    RL --> Q[Async Job Queue / Redis]
    Q --> B[DynamicMicroBatcher: size=16 or 25ms]
    B --> M[QuantizedModelRunner - ONNX / NumPy]
    M -- Success --> R[GET /jobs/:id Completed]
    M -- Malformed / Error --> RT{Exponential Backoff Retries}
    RT -- Max Retries Exceeded --> D[Dead-Letter Queue DLQ]
```

---

## Quickstart

```bash
make setup
make test
make benchmark
make run
```

---

## Load Test Comparison (`benchmarks/load_test.py` · 500 Concurrent Requests)

Measured locally on Apple Silicon (`benchmarks/results.json`):

| Mode | Throughput (req/sec) | P50 Latency (ms) | P95 Latency (ms) | P99 Latency (ms) | Peak Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single-Item Sequential** | 1,611.1 | 0.617 | 0.649 | 0.683 | 38.02 |
| **Dynamic Micro-Batched (`avg=15.62`)** | **11,941.6** | 11.651 | 12.163 | 12.249 | 38.02 |

---

## Project Structure

```text
├── .github/workflows/ci.yml
├── api/
│   └── main.py                # FastAPI /jobs, /jobs/{id}, /health + rate limiter
├── worker/
│   ├── batcher.py             # DynamicMicroBatcher (batch_size=16, max_wait_ms=25)
│   ├── model_runner.py        # Quantized ONNX Runtime / NumPy runner
│   └── tasks.py               # WorkerPool with backoff retries & DLQ
├── benchmarks/
│   ├── load_test.py
│   └── results.json
├── tests/
│   ├── test_api_flow.py
│   ├── test_batcher.py
│   └── test_dlq.py
├── Dockerfile
├── Makefile
├── docker-compose.yml
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.
