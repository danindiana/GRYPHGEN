"""Offline security and regression tests for GRYPHGEN RAG (CAG, SimGRAG, common)."""

import numpy as np
import pytest

from cag.db_interface import DatabaseInterface
from cag.kv_cache import KVCache, KVCacheStore
from common.config import load_config
from common.utils import load_embeddings, save_embeddings
from simgrag.gsd_calculator import GSDCalculator
from simgrag.pattern_generator import PatternGraph, Triple
from simgrag.subgraph_retriever import KnowledgeGraph, SubgraphRetriever


class _FakeEmbeddingModel:
    """Deterministic unit-norm embeddings for offline testing."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def encode(self, text: str, normalize_embeddings: bool = True, convert_to_numpy: bool = True):
        vec = np.array(self._mapping.get(text, [1.0, 0.0, 0.0]), dtype=np.float32)
        if normalize_embeddings:
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
        return vec


def test_kv_cache_path_traversal_rejected(tmp_path):
    store = KVCacheStore(cache_dir=tmp_path, device="cpu")
    dummy = KVCache(document_ids=[1], past_key_values=None, metadata={"ok": True})

    for bad_name in ("../escape", "sub/dir", "a\\b", "", ".."):
        with pytest.raises(ValueError):
            store.save_cache(dummy, bad_name)
        with pytest.raises(ValueError):
            store.load_cache(bad_name)
        with pytest.raises(ValueError):
            store.delete_cache(bad_name)

    path = store.save_cache(dummy, "valid_cache")
    assert path.exists()
    loaded = store.load_cache("valid_cache")
    assert loaded is not None
    assert loaded.document_ids == [1]
    assert store.delete_cache("valid_cache") is True


def test_db_pagination_and_foreign_key_cascade(tmp_path):
    db_path = tmp_path / "docs.db"
    with DatabaseInterface(db_path) as db:
        db.create_tables()
        id1 = db.add_document("doc 1", {"k": 1}, embedding=[0.1, 0.2])
        db.add_document("doc 2", {"k": 2})
        db.add_document("doc 3", {"k": 3})

        page = db.get_all_documents(limit=2, offset=1)
        assert [d.content for d in page] == ["doc 2", "doc 3"]

        assert db.delete_document(id1) is True
        cur = db.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM embeddings WHERE document_id = ?", (id1,))
        assert cur.fetchone()[0] == 0


def test_embeddings_save_load_without_pickle(tmp_path):
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    out = tmp_path / "emb.npz"
    save_embeddings(arr, out, metadata={"model": "test", "dim": 2})
    loaded = load_embeddings(out)
    assert np.allclose(loaded["embeddings"], arr)
    assert loaded["metadata"] == {"model": "test", "dim": 2}


def test_load_config_handles_empty_yaml(tmp_path):
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("")
    cfg = load_config(empty_yaml)
    assert cfg.random_seed == 42


def test_subgraph_retriever_dfs_backtracking_preserves_existing_mapping():
    kg = KnowledgeGraph()
    kg.add_triples([
        Triple("Matrix", "directed_by", "Wachowskis"),
        Triple("Matrix", "starring", "Keanu"),
        Triple("Matrix", "genre", "SciFi"),
        Triple("Wachowskis", "worked_with", "Keanu"),
    ])

    fake_model = _FakeEmbeddingModel({
        "Matrix": [1.0, 0.0, 0.0],
        "Wachowskis": [0.0, 1.0, 0.0],
        "Keanu": [0.0, 0.0, 1.0],
        "SciFi": [0.5, 0.5, 0.0],
        "directed_by": [0.7, 0.7, 0.0],
        "starring": [0.7, 0.0, 0.7],
        "genre": [0.3, 0.3, 0.3],
        "worked_with": [0.0, 0.7, 0.7],
    })
    calc = GSDCalculator(embedding_model=fake_model, device="cpu")
    retriever = SubgraphRetriever(kg, calc, top_k=2, max_candidates=4)

    # Triangle pattern where 'Keanu' is mapped on triple 2 and checked again on triple 3
    pattern = PatternGraph(
        triples=[
            Triple("Matrix", "directed_by", "Wachowskis"),
            Triple("Matrix", "starring", "Keanu"),
            Triple("Wachowskis", "worked_with", "Keanu"),
        ],
        query="Who directed Matrix and worked with Keanu?",
    )
    results = retriever.retrieve_top_k(pattern)
    assert len(results) >= 1
    assert results[0].gsd == pytest.approx(0.0, abs=1e-5)
    assert len(results[0].triples) == 3
