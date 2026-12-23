import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

from src.document_processing.doc_processor import DocumentChunk
from src.embeddings.embedding_generator import E5_DIMENSION, E5_MODEL_NAME, EmbeddedChunk
from src.vector_database.faiss_vector_db import FAISSVectorStore


ROOT = Path(__file__).resolve().parents[1]


def _store(directory: Path) -> FAISSVectorStore:
    return FAISSVectorStore(
        index_path=str(directory / "index.bin"),
        meta_db_path=str(directory / "metadata.db"),
        embedding_dim=E5_DIMENSION,
    )


def _embedded(chunk_id: str = "chunk-1", value: float = 1.0) -> EmbeddedChunk:
    vector = np.zeros(E5_DIMENSION, dtype=np.float32)
    vector[0] = value
    chunk = DocumentChunk(
        content=f"content for {chunk_id}",
        source_file="source.txt",
        source_type="txt",
        chunk_index=0,
        chunk_id=chunk_id,
    )
    return EmbeddedChunk(chunk, vector, E5_MODEL_NAME)


def _insert(store: FAISSVectorStore, chunk_id: str = "chunk-1") -> list[str]:
    return store.insert_embeddings(
        [_embedded(chunk_id)],
        doc_id="doc-1",
        source_file="source.txt",
        source_type="txt",
        embedding_model=E5_MODEL_NAME,
    )


def test_insert_sqlite_failure_rolls_back_and_retry_succeeds(tmp_path):
    store = _store(tmp_path)
    conn = store._get_db()
    conn.execute(
        """CREATE TRIGGER reject_chunk BEFORE INSERT ON chunks
           BEGIN SELECT RAISE(ABORT, 'injected insert failure'); END"""
    )
    conn.commit()

    with pytest.raises(sqlite3.IntegrityError, match="injected insert failure"):
        _insert(store)

    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert store.index.ntotal == 0
    assert store.consistency_check()["consistent"]
    conn.execute("DROP TRIGGER reject_chunk")
    conn.commit()

    assert _insert(store) == ["chunk-1"]
    assert store.index.ntotal == 1
    assert store.consistency_check()["consistent"]


def test_failure_after_stage_before_commit_discards_generation(tmp_path, monkeypatch):
    store = _store(tmp_path)
    original_pointer = store._active_index_state(store._get_db())

    def fail_before_pointer_update(*_args):
        raise RuntimeError("injected pre-commit failure")

    monkeypatch.setattr(store, "_set_active_generation", fail_before_pointer_update)
    with pytest.raises(RuntimeError, match="injected pre-commit failure"):
        _insert(store)

    assert store._get_db().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert store.index.ntotal == 0
    assert store._active_index_state(store._get_db()) == original_pointer
    assert not list(tmp_path.glob("index.generation-*.bin"))
    assert store.consistency_check()["consistent"]


def test_committed_generation_is_visible_after_activation_failure_and_retry(
    tmp_path, monkeypatch
):
    store = _store(tmp_path)

    def fail_after_commit(*_args):
        raise RuntimeError("injected post-commit failure")

    monkeypatch.setattr(store, "_activate_generation", fail_after_commit)
    with pytest.raises(RuntimeError, match="injected post-commit failure"):
        _insert(store)

    assert store._get_db().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
    monkeypatch.undo()

    assert store.consistency_check()["consistent"]
    assert store.index.ntotal == 1
    assert _insert(store) == ["chunk-1"]
    assert store.index.ntotal == 1
    assert store.consistency_check()["consistent"]


def test_process_crash_after_staging_keeps_active_generation_consistent(tmp_path):
    script = r"""
import os
import numpy as np
from types import SimpleNamespace
from src.vector_database.faiss_vector_db import FAISSVectorStore

E5_DIMENSION = 384
E5_MODEL_NAME = "intfloat/multilingual-e5-small"
store = FAISSVectorStore(
    index_path=os.environ["TEST_INDEX"],
    meta_db_path=os.environ["TEST_DB"],
    embedding_dim=E5_DIMENSION,
)
chunk = SimpleNamespace(
    content="crash scenario", source_file="source.txt", source_type="txt",
    chunk_id="crash-chunk", page_number=None, chunk_index=0,
    start_char=None, end_char=None, metadata={},
)
vector = np.zeros(E5_DIMENSION, dtype=np.float32)
vector[0] = 1
store._set_active_generation = lambda *_args: os._exit(73)
store.insert_embeddings(
    [SimpleNamespace(chunk=chunk, embedding=vector)],
    doc_id="doc-crash", source_file="source.txt", source_type="txt",
    embedding_model=E5_MODEL_NAME,
)
"""
    env = os.environ.copy()
    env["TEST_INDEX"] = str(tmp_path / "index.bin")
    env["TEST_DB"] = str(tmp_path / "metadata.db")
    crashed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert crashed.returncode == 73, crashed.stderr

    reopened = _store(tmp_path)
    assert reopened._get_db().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert reopened.index.ntotal == 0
    assert reopened.consistency_check()["consistent"]
    assert _insert(reopened, "crash-chunk") == ["crash-chunk"]
    assert reopened.consistency_check()["consistent"]


def test_delete_staging_failure_preserves_rows_and_retry_deletes_atomically(
    tmp_path, monkeypatch
):
    store = _store(tmp_path)
    _insert(store)

    def fail_stage(*_args):
        raise OSError("injected stage write failure")

    monkeypatch.setattr(store, "_stage_index_generation", fail_stage)
    with pytest.raises(OSError, match="injected stage write failure"):
        store.delete_chunk("chunk-1")

    assert store._get_db().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
    assert store.index.ntotal == 1
    assert store.consistency_check()["consistent"]

    monkeypatch.undo()
    assert store.delete_chunk("chunk-1")
    assert store.index.ntotal == 0
    assert store.consistency_check()["consistent"]


def test_delete_document_commits_sqlite_and_faiss_together(tmp_path):
    store = _store(tmp_path)
    store.insert_embeddings(
        [_embedded("chunk-a"), _embedded("chunk-b", 0.5)],
        doc_id="doc-delete",
        source_file="source.txt",
        source_type="txt",
        embedding_model=E5_MODEL_NAME,
    )

    assert store.delete_document("doc-delete") == 2
    assert store.index.ntotal == 0
    assert store.consistency_check()["consistent"]

    reopened = _store(tmp_path)
    assert reopened.index.ntotal == 0
    assert reopened.consistency_check()["consistent"]


class _TestEmbeddingGenerator:
    def get_model_name(self):
        return E5_MODEL_NAME

    def get_embedding_dimension(self):
        return E5_DIMENSION

    def generate_embeddings(self, chunks):
        return [_embedded(chunk.chunk_id) for chunk in chunks]


def test_recovery_stages_missing_vectors_and_can_retry(tmp_path, monkeypatch):
    store = _store(tmp_path)
    _insert(store)
    store.index.remove_ids(np.asarray([0], dtype=np.int64))

    def fail_stage(*_args):
        raise OSError("injected recovery stage failure")

    monkeypatch.setattr(store, "_stage_index_generation", fail_stage)
    with pytest.raises(OSError, match="injected recovery stage failure"):
        store.recover_index(_TestEmbeddingGenerator())
    assert store._get_db().execute(
        "SELECT row_id FROM chunks WHERE chunk_id = 'chunk-1'"
    ).fetchone()[0] == 0
    assert store.index.ntotal == 0
    assert store.diagnose_integrity()["missing_vectors"] == 1

    monkeypatch.undo()
    result = store.recover_index(_TestEmbeddingGenerator())
    assert result["recovered_vectors"] == 1
    assert result["consistent_after_recovery"]
    assert store.index.ntotal == 1


def test_backup_restore_keeps_generation_and_sqlite_pair_consistent(tmp_path):
    store = _store(tmp_path)
    _insert(store, "keep")
    backup_dir = tmp_path / "backups"
    index_backup, db_backup = store.backup(str(backup_dir))
    _insert(store, "later")

    store.restore(index_backup, db_backup)
    assert store.index.ntotal == 1
    rows = store._get_db().execute(
        "SELECT chunk_id FROM chunks ORDER BY chunk_id"
    ).fetchall()
    assert [row["chunk_id"] for row in rows] == ["keep"]
    assert store.consistency_check()["consistent"]


def test_reindex_promotes_only_a_complete_sqlite_generation(tmp_path):
    from scripts.reindex_course import _activate_rebuilt_generation

    db_path = tmp_path / "reindex.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE chunks (row_id INTEGER PRIMARY KEY, chunk_id TEXT)"
    )
    conn.executemany(
        "INSERT INTO chunks (row_id, chunk_id) VALUES (?, ?)",
        [(1, "one"), (2, "two")],
    )
    conn.commit()
    conn.close()

    target = tmp_path / "index.bin"
    candidate_path = tmp_path / "candidate.bin"
    candidate = faiss.IndexIDMap2(faiss.IndexFlatIP(2))
    candidate.add_with_ids(
        np.asarray([[1, 0], [0, 1]], dtype=np.float32),
        np.asarray([1, 2], dtype=np.int64),
    )
    faiss.write_index(candidate, str(candidate_path))

    active_path = _activate_rebuilt_generation(
        db_path, target, candidate_path, E5_MODEL_NAME, "all-courses", 2
    )
    conn = sqlite3.connect(db_path)
    state = conn.execute(
        "SELECT active_index_path, generation FROM vector_index_state"
    ).fetchone()
    conn.close()
    assert Path(state[0]) == active_path
    assert state[1] == 1
    assert faiss.read_index(str(active_path)).ntotal == 2


def test_reindex_rejects_partial_candidate_without_publishing(tmp_path):
    from scripts.reindex_course import _activate_rebuilt_generation

    db_path = tmp_path / "reindex.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE chunks (row_id INTEGER PRIMARY KEY, chunk_id TEXT)"
    )
    conn.executemany(
        "INSERT INTO chunks (row_id, chunk_id) VALUES (?, ?)",
        [(1, "one"), (2, "two")],
    )
    conn.commit()
    conn.close()

    target = tmp_path / "index.bin"
    candidate_path = tmp_path / "candidate.bin"
    candidate = faiss.IndexIDMap2(faiss.IndexFlatIP(2))
    candidate.add_with_ids(
        np.asarray([[1, 0]], dtype=np.float32), np.asarray([1], dtype=np.int64)
    )
    faiss.write_index(candidate, str(candidate_path))

    with pytest.raises(RuntimeError, match="does not match every SQLite chunk"):
        _activate_rebuilt_generation(
            db_path, target, candidate_path, E5_MODEL_NAME, "course-a", 1
        )
    conn = sqlite3.connect(db_path)
    state_table = conn.execute(
        """SELECT 1 FROM sqlite_master
           WHERE type = 'table' AND name = 'vector_index_state'"""
    ).fetchone()
    conn.close()
    assert state_table is None
    assert not list(tmp_path.glob("index.generation-*.bin"))


def test_save_index_rejects_mismatched_metadata_without_publishing(tmp_path):
    store = _store(tmp_path)
    orphan = np.zeros((1, E5_DIMENSION), dtype=np.float32)
    orphan[0, 0] = 1
    store.index.add_with_ids(orphan, np.asarray([552], dtype=np.int64))

    with pytest.raises(RuntimeError, match="does not match SQLite"):
        store._save_index()

    assert store._active_index_state(store._get_db())[0] == store._base_index_path
    assert store._get_db().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    store._db.close()

