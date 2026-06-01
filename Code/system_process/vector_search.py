from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import (
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_M,
    TURBOQUANT_BITS,
    TURBOQUANT_SEED,
)
from turboquant import TurboQuantV3


def _load_hnswlib():
    try:
        import hnswlib
    except ImportError as exc:
        raise RuntimeError(
            "HNSW search requires hnswlib. Install backend dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc
    return hnswlib


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32, copy=False)


@dataclass(frozen=True)
class HnswSettings:
    use_turboquant: bool = False
    m: int = HNSW_M
    ef_construction: int = HNSW_EF_CONSTRUCTION
    ef_search: int = HNSW_EF_SEARCH
    turboquant_bits: int = TURBOQUANT_BITS
    turboquant_seed: int = TURBOQUANT_SEED


@dataclass(frozen=True)
class SearchMatch:
    index: int
    score: float


@dataclass(frozen=True)
class SearchOutput:
    matches: list[SearchMatch]
    metadata: dict


class HnswMomentSearch:
    """Build and query an in-memory HNSW index for one video's moments."""

    def __init__(self, settings: HnswSettings | None = None) -> None:
        self.settings = settings or HnswSettings()
        if self.settings.use_turboquant and self.settings.turboquant_bits != TurboQuantV3.bits:
            raise ValueError("TurboQuant V3 retrieval currently supports only 2-bit Lloyd-Max")

    def metadata(self, count: int, packed_bytes: int | None = None) -> dict:
        turboquant = {"enabled": self.settings.use_turboquant}
        if self.settings.use_turboquant:
            turboquant.update(
                {
                    "version": TurboQuantV3.version,
                    "bits": self.settings.turboquant_bits,
                    "quantizer": TurboQuantV3.quantizer,
                    "packed_bytes": packed_bytes or 0,
                }
            )
        return {
            "engine": "hnswlib",
            "space": "inner_product",
            "indexed_moments": count,
            "hnsw": {
                "m": self.settings.m,
                "ef_construction": self.settings.ef_construction,
                "ef_search": self.settings.ef_search,
            },
            "turboquant": turboquant,
        }

    def search(self, vectors: np.ndarray, query_vector: np.ndarray, top_k: int) -> SearchOutput:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("vectors must be a two-dimensional matrix")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if matrix.shape[0] == 0:
            return SearchOutput([], self.metadata(0))

        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != matrix.shape[1]:
            raise ValueError("Query dimension does not match indexed vectors")

        matrix = _normalize_rows(matrix)
        query = _normalize_rows(query)[0]
        packed_bytes = None
        if self.settings.use_turboquant:
            codec = TurboQuantV3(matrix.shape[1], seed=self.settings.turboquant_seed)
            codes, indexed_vectors = codec.encode_and_reconstruct(matrix)
            indexed_query = codec.transform_query(query)
            packed_bytes = codes.nbytes
        else:
            indexed_vectors = matrix
            indexed_query = query

        count = int(matrix.shape[0])
        k = min(int(top_k), count)
        hnswlib = _load_hnswlib()
        index = hnswlib.Index(space="ip", dim=int(matrix.shape[1]))
        index.init_index(
            max_elements=count,
            ef_construction=self.settings.ef_construction,
            M=self.settings.m,
        )
        index.add_items(indexed_vectors, np.arange(count))
        index.set_ef(max(k, self.settings.ef_search))
        labels, distances = index.knn_query(indexed_query.reshape(1, -1), k=k)

        matches = [
            SearchMatch(int(label), float(1.0 - distance))
            for label, distance in zip(labels[0], distances[0])
        ]
        return SearchOutput(matches, self.metadata(count, packed_bytes))
