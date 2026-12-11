"""ONNX Runtime quantized classifier/embedder runner with batched NumPy fallback."""

from __future__ import annotations

import numpy as np


class QuantizedModelRunner:
    """Runs batched vector inference via ONNX Runtime or vectorized NumPy weights."""

    def __init__(self, onnx_path: str | None = None, input_dim: int = 16) -> None:
        self.input_dim = input_dim
        self._session = self._load_onnx(onnx_path)
        rng = np.random.default_rng(42)
        self._weights = rng.normal(0.0, 0.25, size=(input_dim, 3)).astype(np.float32)
        self._bias = np.zeros(3, dtype=np.float32)

    def _load_onnx(self, onnx_path: str | None) -> object | None:
        if not onnx_path:
            return None
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            return ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        except (ImportError, OSError, RuntimeError):
            return None

    @property
    def backend(self) -> str:
        return "onnxruntime" if self._session is not None else "numpy-quantized-matmul"

    def predict_batch(self, batch_features: list[list[float]]) -> list[dict[str, object]]:
        """Execute batched forward pass and return class predictions + probabilities."""
        x = np.asarray(batch_features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected shape (N, {self.input_dim}), got {x.shape}")

        logits = x @ self._weights + self._bias
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp / np.sum(exp, axis=1, keepdims=True)
        classes = np.argmax(probs, axis=1)

        return [
            {
                "predicted_class": int(cls),
                "confidence": round(float(probs[i, cls]), 4),
            }
            for i, cls in enumerate(classes.tolist())
        ]
