from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


SYSTEM_DIR = Path(__file__).resolve().parents[1] / "system_process"
sys.path.insert(0, str(SYSTEM_DIR))

import vector_search  # noqa: E402
from turboquant import TurboQuantV3, pack_2bit, unpack_2bit  # noqa: E402


class ExactInnerProductIndex:
    last_instance = None

    def __init__(self, space: str, dim: int) -> None:
        assert space == "ip"
        self.dim = dim
        self.vectors = None
        self.ef = None
        ExactInnerProductIndex.last_instance = self

    def init_index(self, **kwargs) -> None:
        self.init_options = kwargs

    def add_items(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.ids = ids

    def set_ef(self, ef: int) -> None:
        self.ef = ef

    def knn_query(self, query: np.ndarray, k: int):
        scores = self.vectors @ query[0]
        order = np.argsort(-scores)[:k]
        return self.ids[order][None, :], (1.0 - scores[order])[None, :]


class FakeHnswlib:
    Index = ExactInnerProductIndex


def test_pack_2bit_round_trips_non_aligned_dimension() -> None:
    codes = np.asarray([[0, 1, 2, 3, 1, 2, 0, 3, 2, 1, 0, 3, 0, 2, 1, 3, 2]], dtype=np.uint8)

    packed = pack_2bit(codes)

    assert packed.shape == (1, 2)
    np.testing.assert_array_equal(unpack_2bit(packed, codes.shape[1]), codes)


def test_turboquant_v3_produces_packed_reconstructed_vectors() -> None:
    vectors = np.arange(54, dtype=np.float32).reshape(3, 18) - 25
    codec = TurboQuantV3(dimension=18, seed=7)

    packed, reconstructed = codec.encode_and_reconstruct(vectors)

    assert packed.nbytes == 3 * 2 * np.dtype(np.uint32).itemsize
    assert reconstructed.shape == vectors.shape
    assert set(np.unique(reconstructed)).issubset(set(codec.centroids))
    assert np.linalg.norm(codec.transform_query(vectors[0])) == pytest.approx(1.0, abs=1e-5)


def test_exact_search_is_the_default_engine() -> None:
    vectors = np.asarray([[3.0, 0.0], [0.0, 2.0], [-2.0, 0.0]], dtype=np.float32)
    query = np.asarray([5.0, 0.0], dtype=np.float32)

    output = vector_search.HnswMomentSearch().search(vectors, query, top_k=10)

    assert [match.index for match in output.matches] == [0, 1, 2]
    assert output.matches[0].score == pytest.approx(1.0)
    assert output.matches[2].score == pytest.approx(-1.0)
    assert output.metadata["engine"] == "exact"
    assert output.metadata["hnsw"]["enabled"] is False
    assert output.metadata["turboquant"] == {"enabled": False}
    assert output.metadata["reranker"]["enabled"] is False


def test_exact_search_matches_brute_force_topk() -> None:
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((40, 16)).astype(np.float32)
    query = rng.standard_normal(16).astype(np.float32)

    normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    q = query / np.linalg.norm(query)
    expected = list(np.argsort(-(normalized @ q))[:5])

    output = vector_search.HnswMomentSearch().search(vectors, query, top_k=5)
    assert [m.index for m in output.matches] == expected


def test_hnsw_first_stage_normalizes_and_reranks(monkeypatch) -> None:
    monkeypatch.setattr(vector_search, "_load_hnswlib", lambda: FakeHnswlib)
    vectors = np.asarray([[3.0, 0.0], [0.0, 2.0], [-2.0, 0.0]], dtype=np.float32)
    query = np.asarray([5.0, 0.0], dtype=np.float32)
    settings = vector_search.HnswSettings(use_hnsw=True)

    output = vector_search.HnswMomentSearch(settings).search(vectors, query, top_k=10)

    assert [match.index for match in output.matches] == [0, 1, 2]
    assert output.matches[0].score == pytest.approx(1.0)
    assert output.metadata["engine"] == "hnswlib"
    assert output.metadata["hnsw"]["enabled"] is True
    assert output.metadata["reranker"]["enabled"] is True
    np.testing.assert_allclose(
        ExactInnerProductIndex.last_instance.vectors,
        np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32),
    )


def test_turboquant_first_stage_with_exact_rerank() -> None:
    vectors = np.eye(18, dtype=np.float32)[:3]
    settings = vector_search.HnswSettings(use_turboquant=True, turboquant_seed=13)

    output = vector_search.HnswMomentSearch(settings).search(vectors, vectors[0], top_k=2)

    assert len(output.matches) == 2
    assert output.matches[0].index == 0
    assert output.matches[0].score == pytest.approx(1.0, abs=1e-5)
    assert output.metadata["engine"] == "exact"
    assert output.metadata["reranker"]["enabled"] is True
    assert output.metadata["turboquant"] == {
        "enabled": True,
        "version": "v3",
        "bits": 2,
        "quantizer": "lloyd-max",
        "packed_bytes": 3 * 2 * np.dtype(np.uint32).itemsize,
    }


def test_hnsw_plus_turboquant_reranks_to_exact_order(monkeypatch) -> None:
    monkeypatch.setattr(vector_search, "_load_hnswlib", lambda: FakeHnswlib)
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((12, 18)).astype(np.float32)
    query = vectors[4].copy()
    settings = vector_search.HnswSettings(use_hnsw=True, use_turboquant=True)

    output = vector_search.HnswMomentSearch(settings).search(vectors, query, top_k=3)

    assert output.metadata["engine"] == "hnswlib"
    assert output.metadata["turboquant"]["enabled"] is True
    assert output.metadata["reranker"]["enabled"] is True
    assert output.matches[0].index == 4
    assert output.matches[0].score == pytest.approx(1.0, abs=1e-5)
