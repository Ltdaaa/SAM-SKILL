from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearTextProjector:
    input_dim: int
    output_dim: int
    weight: np.ndarray | None = None
    bias: np.ndarray | None = None

    def project(self, text_embedding: np.ndarray) -> np.ndarray:
        vector = np.asarray(text_embedding, dtype=np.float32)
        if vector.ndim != 1 or vector.shape[0] != self.input_dim:
            raise ValueError("text_embedding must be a vector matching input_dim")
        if self.weight is None:
            projected = self._identity_slice(vector)
        else:
            weight = np.asarray(self.weight, dtype=np.float32)
            if weight.shape != (self.output_dim, self.input_dim):
                raise ValueError("weight must have shape (output_dim, input_dim)")
            projected = weight @ vector
        if self.bias is not None:
            bias = np.asarray(self.bias, dtype=np.float32)
            if bias.shape != (self.output_dim,):
                raise ValueError("bias must have shape (output_dim,)")
            projected = projected + bias
        return _normalize(projected)

    def _identity_slice(self, vector: np.ndarray) -> np.ndarray:
        projected = np.zeros((self.output_dim,), dtype=np.float32)
        shared_dim = min(self.input_dim, self.output_dim)
        projected[:shared_dim] = vector[:shared_dim]
        return projected


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        return np.zeros_like(vector, dtype=np.float32)
    return (vector / norm).astype(np.float32)
