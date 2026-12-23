"""
Safe, course-scoped FAISS reindex helper.

The script reads chunk metadata from SQLite through a read-only connection and
writes a brand new FAISS index file with the active local embedding model.
The metadata database is never modified. Use this to recover from an index
that was built with an embedding model different from the active one.

Usage example::

    python scripts/reindex_course.py \
        --db-path data/local_memory.db \
        --index-path data/faiss_index.bin \
        --course-id course-123 \
        --backup-dir data/faiss_backups \
        --dry-run

Chunk metadata is read through a read-only connection. Promotion updates only
the additive active-generation pointer in SQLite; the rebuilt index keeps the
``chunks.row_id`` values as FAISS ids used by search.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import faiss
import numpy as np

# Allow direct execution from any working directory (python scripts/reindex_course.py).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import config
from src.document_processing.doc_processor import DocumentChunk
from src.vector_database.faiss_vector_db import FAISSVectorStore

logger = logging.getLogger("reindex_course")

BATCH_SIZE = 32
APPROVED_STATUS = "approved"
PUBLISHED_STATUS = "published"
UNKNOWN_MODEL = "<unknown>"


# ---------------------------------------------------------------------------
# CLI and small helpers
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild a FAISS index from stored chunks using the active embedding "
            "model. Use --course-id for one course or --all-courses for a full "
            "index. Metadata DB rows are never modified."
        )
    )
    parser.add_argument("--db-path", required=True, help="Path to the SQLite metadata database (read only).")
    parser.add_argument("--index-path", required=True, help="Path of the FAISS index file to replace.")
    parser.add_argument("--course-id", help="Only chunks for this course are indexed.")
    parser.add_argument(
        "--all-courses",
        action="store_true",
        help="Index approved chunks from every course (recommended for a shared index).",
    )
    parser.add_argument(
        "--backup-dir",
        default=None,
        help="Directory for the timestamped index backup (default: <index parent>/faiss_index_backups).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned counts and compatibility information; write nothing.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm reindexing when stored embedding models are incompatible or unknown.",
    )
    return parser.parse_args(argv)


def _readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Open the metadata DB strictly read-only; fail if the file is missing."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Metadata database not found: {db_path}")
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _tables(conn: sqlite3.Connection) -> Set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    return {str(row["name"]) for row in rows}


def _columns(conn: sqlite3.Connection, table: str) -> Set[str]:
    if table not in _tables(conn):
        return set()
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row["name"]) for row in rows}


def _parse_json(raw: Any) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _metadata_course_id(raw: Any) -> Optional[str]:
    """Fallback course lookup for legacy rows without a chunks.course_id column."""
    return _parse_json(raw).get("course_id")


# ---------------------------------------------------------------------------
# Metadata inspection (all SELECT only)
# ---------------------------------------------------------------------------

def _load_eligible_chunks(
    conn: sqlite3.Connection, course_id: Optional[str]
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Return approved/published chunks for one course or all courses.

    ``course_id=None`` means all courses. The metadata DB is only read.
    """
    chunk_columns = _columns(conn, "chunks")
    required = {"chunk_id", "doc_id", "content", "source_file", "source_type", "row_id"}
    missing = required - chunk_columns
    if missing:
        raise RuntimeError(
            "chunks table is missing required columns: " + ", ".join(sorted(missing))
        )

    select_parts = [f"c.{column}" for column in sorted(chunk_columns)]
    joins: List[str] = []

    status_columns = _columns(conn, "source_status")
    has_status = "source_status" in _tables(conn)
    if has_status:
        joins.append("LEFT JOIN source_status ss ON ss.doc_id = c.doc_id")
        if "enabled" in status_columns:
            select_parts.append("ss.enabled AS ss_enabled")
        if "governance_status" in status_columns:
            select_parts.append("ss.governance_status AS ss_governance_status")

    document_columns = _columns(conn, "documents")
    if "documents" in _tables(conn):
        joins.append("LEFT JOIN documents d ON d.doc_id = c.doc_id")
        if "metadata" in document_columns:
            select_parts.append("d.metadata AS doc_metadata")

    material_columns = _columns(conn, "course_materials")
    if "course_materials" in _tables(conn) and "publication_status" in material_columns:
        joins.append("LEFT JOIN course_materials cm ON cm.doc_id = c.doc_id")
        select_parts.append("cm.publication_status AS cm_publication_status")

    scoped = "course_id" in chunk_columns
    if course_id is not None and scoped:
        where_clause = "c.course_id = ?"
        params: Tuple[Any, ...] = (course_id,)
    else:
        # All courses, or a legacy table without a course_id column.
        where_clause = "1 = 1"
        params = ()

    query = (
        "SELECT " + ", ".join(select_parts) + " FROM chunks c "
        + " ".join(joins)
        + " WHERE " + where_clause
        + " ORDER BY c.row_id"
    )
    rows = conn.execute(query, params).fetchall()

    stats = {
        "course_chunks": 0,
        "eligible": 0,
        "skipped_wrong_course": 0,
        "skipped_not_approved": 0,
        "skipped_not_published": 0,
        "skipped_missing_row_id": 0,
    }
    eligible: List[Dict[str, Any]] = []

    for row in rows:
        row_data = dict(row)
        if (
            course_id is not None
            and not scoped
            and _metadata_course_id(row_data.get("metadata")) != course_id
        ):
            stats["skipped_wrong_course"] += 1
            continue
        stats["course_chunks"] += 1

        if has_status and ("ss_enabled" in row_data or "ss_governance_status" in row_data):
            enabled = row_data.get("ss_enabled")
            governance = row_data.get("ss_governance_status") or APPROVED_STATUS
            if (enabled is not None and not bool(enabled)) or governance != APPROVED_STATUS:
                stats["skipped_not_approved"] += 1
                continue

        if "doc_metadata" in row_data or "cm_publication_status" in row_data:
            doc_metadata = _parse_json(row_data.get("doc_metadata"))
            publication_status = (
                doc_metadata.get("publication_status")
                or row_data.get("cm_publication_status")
                or PUBLISHED_STATUS
            )
            if publication_status != PUBLISHED_STATUS:
                stats["skipped_not_published"] += 1
                continue

        if row_data.get("row_id") is None:
            # Without a stored row_id the application cannot map FAISS ids
            # back to chunks after this index is loaded.
            stats["skipped_missing_row_id"] += 1
            continue

        eligible.append(row_data)

    stats["eligible"] = len(eligible)
    return eligible, stats


def _read_sidecar_models(index_path: Path) -> Tuple[Set[str], bool]:
    """Read embedding model names from optional FAISS sidecar metadata files."""
    candidates = [
        Path(str(index_path) + ".meta.json"),
        Path(str(index_path) + ".metadata.json"),
        index_path.with_suffix(".meta.json"),
    ]
    names: Set[str] = set()
    readable = False
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Could not parse FAISS sidecar metadata %s: %s", candidate, exc)
            continue
        readable = True
        if not isinstance(payload, dict):
            continue
        for key in ("embedding_model", "model", "embedding_models", "models"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                names.add(value)
            elif isinstance(value, (list, tuple)):
                names.update(item for item in value if isinstance(item, str) and item)
    return names, readable


def _stored_models(
    conn: sqlite3.Connection, course_id: Optional[str], index_path: Path
) -> Tuple[Set[str], bool]:
    """Collect stored model names from the metadata DB and FAISS sidecars."""
    names: Set[str] = set()
    readable = False
    chunk_columns = _columns(conn, "chunks")

    if "embedding_model" in chunk_columns:
        if "course_id" in chunk_columns:
            if course_id is None:
                rows = conn.execute(
                    "SELECT DISTINCT embedding_model FROM chunks"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT DISTINCT embedding_model FROM chunks WHERE course_id = ?",
                    (course_id,),
                ).fetchall()
            readable = True
        elif "metadata" in chunk_columns:
            rows = conn.execute(
                "SELECT embedding_model, metadata FROM chunks"
            ).fetchall()
            if course_id is not None:
                rows = [
                    row for row in rows
                    if _metadata_course_id(row["metadata"]) == course_id
                ]
            readable = True
        else:
            rows = []
        for row in rows:
            value = row["embedding_model"]
            names.add(value if isinstance(value, str) and value else UNKNOWN_MODEL)

    sidecar_names, sidecar_readable = _read_sidecar_models(index_path)
    names.update(sidecar_names)
    readable = readable or sidecar_readable
    return names, readable


def _compatibility(
    stored_names: Set[str], readable: bool, active_model: str
) -> Tuple[bool, str, List[str]]:
    """Return (compatible, explanation, incompatible model names)."""
    if not readable:
        return (
            False,
            "Embedding model metadata could not be read; pass --yes to confirm reindexing.",
            [],
        )
    incompatible = sorted(name for name in stored_names if name != active_model)
    if incompatible:
        return (
            False,
            "Stored embedding models are incompatible with the active model "
            f"({active_model}): {', '.join(incompatible)}. Pass --yes to confirm reindexing.",
            incompatible,
        )
    return True, f"Stored embedding models match the active model ({active_model}).", []


# ---------------------------------------------------------------------------
# Index build and backup
# ---------------------------------------------------------------------------

def _to_document_chunks(rows: List[Dict[str, Any]]) -> Tuple[List[DocumentChunk], List[int]]:
    chunks: List[DocumentChunk] = []
    row_ids: List[int] = []
    for row in rows:
        metadata = _parse_json(row.get("metadata"))
        metadata.setdefault("course_id", row.get("course_id"))
        chunks.append(
            DocumentChunk(
                content=str(row["content"] or ""),
                source_file=str(row["source_file"] or ""),
                source_type=str(row["source_type"] or "pdf"),
                page_number=row.get("page_number"),
                chunk_index=int(row.get("chunk_index") or 0),
                start_char=row.get("start_char"),
                end_char=row.get("end_char"),
                metadata=metadata,
                chunk_id=str(row["chunk_id"]),
            )
        )
        row_ids.append(int(row["row_id"]))
    return chunks, row_ids


def _build_index(
    rows: List[Dict[str, Any]],
    generator: Any,
    dimension: int,
    temp_index_path: Path,
    scratch_db_path: Path,
) -> int:
    """Build a fresh index at the temp path; return the number of vectors."""
    # A scratch metadata DB keeps FAISSVectorStore's schema initialization away
    # from the real metadata DB. Only the index file is promoted afterwards.
    store = FAISSVectorStore(
        index_path=str(temp_index_path),
        meta_db_path=str(scratch_db_path),
        embedding_dim=dimension,
    )
    chunks, row_ids = _to_document_chunks(rows)
    if len(set(row_ids)) != len(row_ids):
        raise RuntimeError("Duplicate chunks.row_id values found; refusing to build index.")

    vectors: List[np.ndarray] = []
    embedding_model = generator.get_model_name()
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        for embedded in generator.generate_embeddings(batch):
            vector = np.asarray(embedded.embedding, dtype=np.float32).reshape(1, -1)
            if vector.shape[1] != dimension:
                raise RuntimeError(
                    f"Embedding dimension mismatch: expected {dimension}, got {vector.shape[1]}."
                )
            vectors.append(vector)
        logger.info("Embedded %d/%d chunks", len(vectors), len(chunks))

    if len(vectors) != len(row_ids):
        raise RuntimeError("Embedding count does not match the selected chunk count.")

    matrix = np.vstack(vectors).astype(np.float32, copy=False)
    # Match FAISSVectorStore.insert_embeddings: inner product on L2-normalized vectors.
    faiss.normalize_L2(matrix)
    # FAISS ids must stay equal to chunks.row_id for search() to resolve chunks.
    store.index.add_with_ids(matrix, np.array(row_ids, dtype=np.int64))
    faiss.write_index(store.index, str(temp_index_path))

    on_disk = faiss.read_index(str(temp_index_path)).ntotal
    if on_disk != len(row_ids):
        raise RuntimeError(
            f"Built index has {on_disk} vectors, expected {len(row_ids)}; nothing was replaced."
        )
    logger.info("Built new %s index with %d vectors", embedding_model, on_disk)
    return on_disk


def _backup_index(
    target: Path, backup_dir: Path, active_path: Optional[Path] = None
) -> Optional[str]:
    """Copy the existing index to a timestamped backup file, if it exists."""
    source = active_path or target
    if not source.is_file():
        print(f"No existing index file at {source}; no backup created.")
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = target.suffix or ".bin"
    destination = backup_dir / f"{target.stem}_{timestamp}{suffix}"
    shutil.copy2(source, destination)
    print(f"Index backup created: {destination}")
    return str(destination)


def _active_index_state(db_path: Path, target: Path) -> Tuple[Path, int]:
    """Read the active generation, treating a legacy index as generation zero."""
    conn = sqlite3.connect(str(db_path))
    try:
        table = conn.execute(
            """SELECT 1 FROM sqlite_master
               WHERE type = 'table' AND name = 'vector_index_state'"""
        ).fetchone()
        if not table:
            return target, 0
        row = conn.execute(
            """SELECT active_index_path, generation FROM vector_index_state
               WHERE singleton_id = 1"""
        ).fetchone()
        return (Path(row[0]).resolve(), int(row[1])) if row else (target, 0)
    finally:
        conn.close()


def _activate_rebuilt_generation(
    db_path: Path,
    target: Path,
    built_index: Path,
    model: str,
    course_scope: str,
    vector_count: int,
) -> Path:
    """Publish a verified immutable FAISS file with SQLite's active pointer."""
    conn = sqlite3.connect(str(db_path), timeout=30)
    generation_path: Optional[Path] = None
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """CREATE TABLE IF NOT EXISTS vector_index_state (
                   singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                   active_index_path TEXT NOT NULL,
                   generation INTEGER NOT NULL DEFAULT 0
               )"""
        )
        conn.execute(
            """INSERT OR IGNORE INTO vector_index_state
                   (singleton_id, active_index_path, generation)
               VALUES (1, ?, 0)""",
            (str(target),),
        )
        active = conn.execute(
            """SELECT active_index_path, generation FROM vector_index_state
               WHERE singleton_id = 1"""
        ).fetchone()
        if not active:
            raise RuntimeError("Could not initialize the active FAISS generation.")
        generation = int(active[1])
        generation += 1
        generation_path = target.with_name(
            f"{target.stem}.generation-{generation}-{uuid.uuid4().hex}"
            f"{target.suffix or '.bin'}"
        )
        shutil.copy2(built_index, generation_path)
        loaded = faiss.read_index(str(generation_path))
        if loaded.ntotal != vector_count:
            raise RuntimeError("Staged reindex failed vector-count verification.")
        expected_ids = [
            row[0]
            for row in conn.execute(
                "SELECT row_id FROM chunks WHERE row_id IS NOT NULL"
            ).fetchall()
        ]
        actual_ids = set(
            int(row_id)
            for row_id in faiss.vector_to_array(loaded.id_map).tolist()
        )
        if (
            len(expected_ids) != len(set(expected_ids))
            or len(expected_ids) != loaded.ntotal
            or {int(row_id) for row_id in expected_ids} != actual_ids
        ):
            raise RuntimeError(
                "Rebuilt index does not match every SQLite chunk row ID; "
                "the active generation was not changed."
            )

        sidecar = Path(str(generation_path) + ".meta.json")
        sidecar.write_text(
            json.dumps(
                {
                    "embedding_model": model,
                    "rebuilt_at": datetime.now().isoformat(),
                    "course_scope": course_scope,
                    "vector_count": vector_count,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        conn.execute(
            """UPDATE vector_index_state
               SET active_index_path = ?, generation = ?
               WHERE singleton_id = 1""",
            (str(generation_path), generation),
        )
        conn.commit()
        return generation_path
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        if generation_path:
            generation_path.unlink(missing_ok=True)
            Path(str(generation_path) + ".meta.json").unlink(missing_ok=True)
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.all_courses and args.course_id:
        raise ValueError("Use either --course-id or --all-courses, not both.")
    if not args.all_courses and not args.course_id:
        raise ValueError("Provide --course-id or --all-courses.")
    course_id: Optional[str] = None if args.all_courses else args.course_id

    db_path = Path(args.db_path).resolve()
    target = Path(args.index_path).resolve()
    backup_dir = (
        Path(args.backup_dir).resolve()
        if args.backup_dir
        else target.parent / "faiss_index_backups"
    )

    summary: Dict[str, Any] = {
        "status": "started",
        "db_path": str(db_path),
        "index_path": str(target),
        "course_id": course_id or "<all-courses>",
        "backup_dir": str(backup_dir),
        "dry_run": bool(args.dry_run),
        "confirmed": bool(args.yes),
    }

    try:
        if not target.parent.is_dir():
            raise FileNotFoundError(f"Index parent directory does not exist: {target.parent}")

        conn = _readonly_connection(db_path)
        try:
            rows, stats = _load_eligible_chunks(conn, course_id)
            stored_names, metadata_readable = _stored_models(conn, course_id, target)
        finally:
            conn.close()

        # A dry run does not load local model weights or .env; it reports the
        # configured model. A real rebuild loads .env exactly like app.py does
        # before importing the embedding module, so E5_MODEL_DIR is honored.
        generator = None
        if not args.dry_run:
            from dotenv import load_dotenv

            load_dotenv(PROJECT_ROOT / ".env", override=False)
            from src.embeddings.embedding_generator import EmbeddingGenerator

            generator = EmbeddingGenerator()
        active_model = generator.get_model_name() if generator else config.embedding_model()
        dimension = (
            generator.get_embedding_dimension() if generator else config.embedding_dimension()
        )
        compatible, reason, incompatible = _compatibility(
            stored_names, metadata_readable, active_model
        )

        summary.update(stats)
        summary.update({
            "active_model": active_model,
            "embedding_dimension": dimension,
            "model_metadata_readable": metadata_readable,
            "stored_models": sorted(stored_names),
            "incompatible_models": incompatible,
            "compatibility": reason,
            "requires_confirmation": not compatible,
        })

        if not rows:
            summary["status"] = "no_eligible_chunks"
            print("No eligible chunks found; the index was not replaced.")
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 1

        if not compatible and not args.yes:
            if args.dry_run:
                summary["status"] = "dry_run_confirmation_required"
            else:
                summary["status"] = "aborted_confirmation_required"
                print(reason)
                print("No index was written or replaced.")
                print(json.dumps(summary, indent=2, ensure_ascii=False))
                return 2
        else:
            if not compatible:
                print(f"WARNING: {reason}")
                print("Proceeding because --yes was provided.")

        if args.dry_run:
            summary["status"] = "dry_run"
            summary["backup"] = None
            summary["vectors_written"] = 0
            print("Dry run: no files written or replaced.")
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        scope = "all courses" if course_id is None else f"course {course_id}"
        if course_id is None:
            print(
                f"Rebuilding index for {scope} from {len(rows)} eligible chunks "
                f"with {active_model}."
            )
        else:
            print(
                f"Rebuilding index for {scope} from {len(rows)} eligible chunks "
                f"with {active_model}; other courses will not be present in this index file."
            )

        temp_index_path: Optional[Path] = None
        with tempfile.TemporaryDirectory(prefix="faiss-reindex-") as scratch_dir:
            scratch_db_path = Path(scratch_dir) / "scratch_metadata.db"
            fd, temp_name = tempfile.mkstemp(
                dir=str(target.parent),
                prefix=f".{target.stem}.reindex-",
                suffix=".tmp",
            )
            os.close(fd)
            os.unlink(temp_name)
            temp_index_path = Path(temp_name)
            try:
                vector_count = _build_index(
                    rows, generator, dimension, temp_index_path, scratch_db_path
                )
                active_path, _ = _active_index_state(db_path, target)
                backup = _backup_index(target, backup_dir, active_path)
                active_path = _activate_rebuilt_generation(
                    db_path,
                    target,
                    temp_index_path,
                    active_model,
                    course_id or "all-courses",
                    vector_count,
                )
            finally:
                if temp_index_path.exists():
                    try:
                        temp_index_path.unlink()
                    except OSError as exc:
                        logger.warning("Could not remove temporary index %s: %s", temp_index_path, exc)

        summary.update({
            "status": "reindexed",
            "vectors_written": vector_count,
            "backup": backup,
            "active_index_path": str(active_path) if vector_count else None,
            "model_sidecar": (
                str(Path(str(active_path) + ".meta.json")) if vector_count else None
            ),
        })
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = str(exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
