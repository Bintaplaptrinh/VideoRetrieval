from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import (
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_M,
    RERANK_POOL_FACTOR,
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
    """Search configuration.

    The default path is *exact* brute-force cosine search, which is correct and
    fast for the small per-video moment set. ``use_hnsw`` and ``use_turboquant``
    enable an approximate first stage intended for corpus-scale retrieval; when
    either is on, an exact full-precision reranker (``rerank``) re-scores the
    candidate pool so final results keep full-precision accuracy.
    """

    use_turboquant: bool = False
    use_hnsw: bool = False
    rerank: bool = True
    rerank_pool_factor: int = RERANK_POOL_FACTOR
    m: int = HNSW_M
    ef_construction: int = HNSW_EF_CONSTRUCTION
    ef_search: int = HNSW_EF_SEARCH
    turboquant_bits: int = TURBOQUANT_BITS
    turboquant_seed: int = TURBOQUANT_SEED


# Clearer alias for new code; HnswSettings kept for backwards compatibility.
SearchSettings = HnswSettings


@dataclass(frozen=True)
class SearchMatch:
    index: int
    score: float


@dataclass(frozen=True)
class SearchOutput:
    matches: list[SearchMatch]
    metadata: dict


class HnswMomentSearch:
    """Two-stage retrieval over one video's moment embeddings.

    Stage 1 (candidate generation): exact cosine by default, or HNSW /
    TurboQuant-compressed approximate search when enabled.
    Stage 2 (reranking): when stage 1 is approximate, the candidate pool is
    re-scored with exact full-precision cosine similarity.
    """

    def __init__(self, settings: HnswSettings | None = None) -> None:
        self.settings = settings or HnswSettings()
        if self.settings.use_turboquant and self.settings.turboquant_bits != TurboQuantV3.bits:
            raise ValueError("TurboQuant V3 retrieval currently supports only 2-bit Lloyd-Max")

    def metadata(
        self,
        count: int,
        packed_bytes: int | None = None,
        reranked: bool = False,
        candidate_pool: int = 0,
    ) -> dict:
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
            "engine": "hnswlib" if self.settings.use_hnsw else "exact",
            "space": "inner_product",
            "indexed_moments": count,
            "hnsw": {
                "enabled": self.settings.use_hnsw,
                "m": self.settings.m,
                "ef_construction": self.settings.ef_construction,
                "ef_search": self.settings.ef_search,
            },
            "reranker": {
                "enabled": reranked,
                "metric": "cosine",
                "candidate_pool": candidate_pool,
            },
            "turboquant": turboquant,
        }

    def _hnsw_candidates(
        self, indexed_vectors: np.ndarray, indexed_query: np.ndarray, pool: int
    ) -> tuple[np.ndarray, np.ndarray]:
        count, dim = indexed_vectors.shape
        hnswlib = _load_hnswlib()
        index = hnswlib.Index(space="ip", dim=int(dim))
        index.init_index(
            max_elements=count,
            ef_construction=self.settings.ef_construction,
            M=self.settings.m,
        )
        index.add_items(indexed_vectors, np.arange(count))
        index.set_ef(max(pool, self.settings.ef_search))
        labels, distances = index.knn_query(indexed_query.reshape(1, -1), k=pool)
        scores = 1.0 - distances[0]
        return labels[0].astype(int), scores.astype(np.float32)

    @staticmethod
    def _exact_candidates(
        indexed_vectors: np.ndarray, indexed_query: np.ndarray, pool: int
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = indexed_vectors @ indexed_query
        order = np.argsort(-scores)[:pool]
        return order.astype(int), scores[order].astype(np.float32)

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

        # Full-precision normalized representations, always kept for reranking.
        exact_vectors = _normalize_rows(matrix)
        exact_query = _normalize_rows(query)[0]
        count = int(exact_vectors.shape[0])
        k = min(int(top_k), count)

        # Stage 1 representation: optionally TurboQuant-compressed.
        packed_bytes = None
        if self.settings.use_turboquant:
            codec = TurboQuantV3(exact_vectors.shape[1], seed=self.settings.turboquant_seed)
            codes, indexed_vectors = codec.encode_and_reconstruct(exact_vectors)
            indexed_query = codec.transform_query(exact_query)
            packed_bytes = codes.nbytes
        else:
            indexed_vectors = exact_vectors
            indexed_query = exact_query

        approximate = self.settings.use_hnsw or self.settings.use_turboquant
        do_rerank = self.settings.rerank and approximate

        # Stage 1: candidate generation. Pull a wider pool when reranking.
        if do_rerank:
            pool = min(count, max(k, k * max(1, self.settings.rerank_pool_factor)))
        else:
            pool = k

        if self.settings.use_hnsw:
            cand_indices, cand_scores = self._hnsw_candidates(indexed_vectors, indexed_query, pool)
        else:
            cand_indices, cand_scores = self._exact_candidates(indexed_vectors, indexed_query, pool)

        # Stage 2: exact full-precision rerank of the candidate pool.
        if do_rerank and len(cand_indices):
            rerank_scores = exact_vectors[cand_indices] @ exact_query
            order = np.argsort(-rerank_scores)[:k]
            final_indices = cand_indices[order]
            final_scores = rerank_scores[order]
        else:
            final_indices = cand_indices[:k]
            final_scores = cand_scores[:k]

        matches = [
            SearchMatch(int(index), float(score))
            for index, score in zip(final_indices, final_scores)
        ]
        return SearchOutput(
            matches,
            self.metadata(count, packed_bytes, reranked=do_rerank, candidate_pool=int(pool)),
        )
