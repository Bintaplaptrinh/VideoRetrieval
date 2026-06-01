from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


# Lloyd-Max centroids and thresholds for a standard normal distribution.
_CENTROIDS_2BIT = np.asarray(
    [-1.510417608611893, -0.4527800346911237, 0.4527800346911237, 1.510417608611893],
    dtype=np.float32,
)
_BOUNDARIES_2BIT = np.asarray(
    [-0.9815988216515084, 0.0, 0.9815988216515084],
    dtype=np.float32,
)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32, copy=False)


@lru_cache(maxsize=8)
def _rotation_matrix(dimension: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gaussian = rng.standard_normal((dimension, dimension))
    rotation, triangular = np.linalg.qr(gaussian)
    signs = np.sign(np.diag(triangular))
    signs[signs == 0] = 1
    result = (rotation * signs[np.newaxis, :]).astype(np.float32)
    result.flags.writeable = False
    return result


def pack_2bit(indices: np.ndarray) -> np.ndarray:
    """Pack four-level scalar codes into uint32 words, 16 values per word."""
    codes = np.asarray(indices, dtype=np.uint8)
    if codes.ndim != 2:
        raise ValueError("TurboQuant codes must be a two-dimensional matrix")
    if np.any(codes > 3):
        raise ValueError("2-bit TurboQuant codes must be between 0 and 3")

    padding = (-codes.shape[1]) % 16
    if padding:
        codes = np.pad(codes, ((0, 0), (0, padding)), constant_values=0)

    grouped = codes.reshape(codes.shape[0], -1, 16).astype(np.uint32)
    shifts = (np.arange(16, dtype=np.uint32) * 2)[np.newaxis, np.newaxis, :]
    return np.bitwise_or.reduce(grouped << shifts, axis=-1).astype(np.uint32, copy=False)


def unpack_2bit(packed: np.ndarray, dimension: int) -> np.ndarray:
    """Expand packed uint32 words into four-level scalar codes."""
    words = np.asarray(packed, dtype=np.uint32)
    if words.ndim != 2:
        raise ValueError("Packed TurboQuant codes must be a two-dimensional matrix")
    shifts = (np.arange(16, dtype=np.uint32) * 2)[np.newaxis, np.newaxis, :]
    codes = ((words[..., np.newaxis] >> shifts) & np.uint32(0x3)).astype(np.uint8)
    return codes.reshape(words.shape[0], -1)[:, :dimension]


@dataclass(frozen=True)
class TurboQuantCodes:
    packed: np.ndarray
    dimension: int

    @property
    def nbytes(self) -> int:
        return int(self.packed.nbytes)


class TurboQuantV3:
    """TurboQuant V3-style rotated 2-bit Lloyd-Max embedding codec.

    The MLX reference applies this representation to KV-cache tensors. This
    module uses the same normalize, random-rotate, Lloyd-Max-code workflow for
    retrieval embeddings and leaves vectors in rotated space for dot products.
    """

    bits = 2
    version = "v3"
    quantizer = "lloyd-max"

    def __init__(self, dimension: int, seed: int = 42) -> None:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.seed = seed
        scale = np.float32(1.0 / np.sqrt(dimension))
        self.centroids = _CENTROIDS_2BIT * scale
        self.boundaries = _BOUNDARIES_2BIT * scale
        self.rotation = _rotation_matrix(dimension, seed)

    def transform_query(self, vector: np.ndarray) -> np.ndarray:
        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise ValueError("Query dimension does not match TurboQuant dimension")
        return (_normalize_rows(query) @ self.rotation.T)[0].astype(np.float32, copy=False)

    def encode(self, vectors: np.ndarray) -> TurboQuantCodes:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.dimension:
            raise ValueError("Embedding matrix dimension does not match TurboQuant dimension")
        rotated = _normalize_rows(matrix) @ self.rotation.T
        indices = np.searchsorted(self.boundaries, rotated, side="left").astype(np.uint8)
        return TurboQuantCodes(pack_2bit(indices), self.dimension)

    def decode(self, codes: TurboQuantCodes) -> np.ndarray:
        if codes.dimension != self.dimension:
            raise ValueError("Packed codes do not match TurboQuant dimension")
        indices = unpack_2bit(codes.packed, codes.dimension)
        return self.centroids[indices].astype(np.float32, copy=False)

    def encode_and_reconstruct(self, vectors: np.ndarray) -> tuple[TurboQuantCodes, np.ndarray]:
        codes = self.encode(vectors)
        return codes, self.decode(codes)
