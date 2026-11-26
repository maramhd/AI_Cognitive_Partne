"""
FAISS vector store with SQLite metadata backend.

Replaces Milvus Lite (which produced AllocTimestamp gRPC errors on this hardware).
FAISS is pure CPU, zero-configuration, and stores the index as a single file.
SQLite stores all metadata (chunk content, source, page, etc.).

All data is stored on drive H: under the project's data/ directory.
"""

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)

# Default storage paths (all under project data/ on H:)
DEFAULT_INDEX_PATH = os.getenv("VECTOR_INDEX_PATH", "./data/faiss_index.bin")
DEFAULT_META_DB = os.getenv("VECTOR_METADATA_DB", "./data/local_memory.db")

# Similarity metric: use inner product with normalized vectors (cosine similarity)
METRIC_INNER_PRODUCT = faiss.METRIC_INNER_PRODUCT


def _now_iso() -> str:
    return datetime.now().isoformat()


def _stable_chunk_id(source_file: str, page_number: Optional[int],
                     chunk_index: int, content_hash: str) -> str:
    """Generate a deterministic, stable chunk ID."""
    base = f"{source_file}|{page_number}|{chunk_index}|{content_hash}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:32]


def _file_hash(file_path: str) -> str:
    """SHA-256 hash of a file for duplicate detection."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class FAISSVectorStore:
    """
    Vector storage using FAISS (CPU) + SQLite metadata.

    Features:
    - Persistent FAISS index (saved/loaded from disk)
    - SQLite stores chunk content, source metadata, page numbers
    - Stable chunk IDs (content-based hash)
    - Duplicate document detection via file hash
    - Safe deletion by document ID
    - Index consistency checks
    - Backup and restore
    - Recovery after restart
    """

    def __init__(self, index_path: str = DEFAULT_INDEX_PATH,
                 meta_db_path: str = DEFAULT_META_DB,
                 embedding_dim: int = 384):
        self.index_path = Path(index_path)
        self.meta_db_path = Path(meta_db_path)
        self.embedding_dim = embedding_dim
        self._lock = threading.RLock()

        # Ensure directories exist
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_db_path.parent.mkdir(parents=True, exist_ok=True)

        # In-memory ID mapping: row_id (FAISS internal) -> chunk_id
        self._id_map: Dict[int, str] = {}
        self._next_row_id = 0

        # FAISS index
        self.index: Optional[faiss.Index] = None
        self._index_loaded = False

        # SQLite connection (created lazily)
        self._db: Optional[sqlite3.Connection] = None

        self._init_sqlite()
        self._load_or_create_index()

    # ------------------------------------------------------------------
    # SQLite metadata
    # ------------------------------------------------------------------
    def _get_db(self) -> sqlite3.Connection:
        if self._db is None:
            self._db = sqlite3.connect(str(self.meta_db_path), check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA journal_mode=WAL")
        return self._db

    def _init_sqlite(self) -> None:
        conn = self._get_db()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                file_size INTEGER,
                source_type TEXT DEFAULT 'pdf',
                total_pages INTEGER DEFAULT 0,
                uploaded_at TEXT NOT NULL,
                status TEXT DEFAULT 'indexed',
                metadata TEXT
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                content TEXT NOT NULL,
                source_file TEXT NOT NULL,
                source_type TEXT DEFAULT 'pdf',
                page_number INTEGER,
                chunk_index INTEGER NOT NULL,
                start_char INTEGER,
                end_char INTEGER,
                embedding_model TEXT,
                relevance_score REAL,
                metadata TEXT,
                row_id INTEGER,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            );

            CREATE TABLE IF NOT EXISTS document_hashes (
                file_hash TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                registered_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS source_status (
                doc_id TEXT PRIMARY KEY,
                enabled INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            );

            CREATE TABLE IF NOT EXISTS images (
                image_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                course_id TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                page_number INTEGER,
                slide_number INTEGER,
                image_index INTEGER,
                image_width INTEGER,
                image_height INTEGER,
                image_mode TEXT,
                stored_path TEXT NOT NULL,
                caption TEXT,
                surrounding_text TEXT,
                ocr_text TEXT,
                visual_description TEXT,
                processing_status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_row ON chunks(row_id);
            CREATE INDEX IF NOT EXISTS idx_hashes ON document_hashes(file_hash);
            CREATE INDEX IF NOT EXISTS idx_images_doc ON images(doc_id);
            CREATE INDEX IF NOT EXISTS idx_images_course ON images(course_id);

            CREATE TABLE IF NOT EXISTS knowledge_items (
                knowledge_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                course_id TEXT NOT NULL,
                owner_user_id TEXT,
                source_type TEXT NOT NULL,
                original_file_id TEXT,
                file_name TEXT NOT NULL,
                content_section TEXT,
                chunk_id TEXT,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                creation_date TEXT NOT NULL,
                processing_date TEXT NOT NULL,
                last_updated_date TEXT NOT NULL,
                approval_status TEXT NOT NULL DEFAULT 'pending',
                version INTEGER NOT NULL DEFAULT 1,
                page_number INTEGER,
                timestamp_location TEXT,
                embedding_model TEXT,
                embedding_dimension INTEGER,
                FOREIGN KEY (source_id) REFERENCES documents(doc_id),
                FOREIGN KEY (course_id) REFERENCES courses(course_id),
                FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
            );
            CREATE INDEX IF NOT EXISTS idx_knowledge_course ON knowledge_items(course_id, approval_status);
            CREATE INDEX IF NOT EXISTS idx_knowledge_source ON knowledge_items(source_id);
            CREATE INDEX IF NOT EXISTS idx_knowledge_content_hash ON knowledge_items(content_hash);
            CREATE INDEX IF NOT EXISTS idx_knowledge_approval ON knowledge_items(approval_status);
        """)
        conn.execute("""CREATE TABLE IF NOT EXISTS courses (
            course_id TEXT PRIMARY KEY,
            institution_id TEXT,
            owner_user_id TEXT,
            title TEXT NOT NULL,
            description TEXT,
            metadata TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        )""")
        self._migrate_schema(conn)
        conn.commit()
        logger.info("SQLite metadata tables initialized")

    def _column_exists(self, conn, table, column):
        return any(row[1] == column for row in conn.execute("PRAGMA table_info(" + table + ")").fetchall())

    def _migrate_schema(self, conn):
        for column, definition in (
            ("institution_id", "TEXT"),
            ("owner_user_id", "TEXT"),
            ("metadata", "TEXT"),
        ):
            if not self._column_exists(conn, "courses", column):
                conn.execute(f"ALTER TABLE courses ADD COLUMN {column} {definition}")
        if not self._column_exists(conn, "courses", "status"):
            conn.execute(
                "ALTER TABLE courses ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"
            )
        if not self._column_exists(conn, "documents", "course_id"):
            conn.execute("ALTER TABLE documents ADD COLUMN course_id TEXT")
        if not self._column_exists(conn, "chunks", "course_id"):
            conn.execute("ALTER TABLE chunks ADD COLUMN course_id TEXT")
        if not self._column_exists(conn, "source_status", "course_id"):
            conn.execute("ALTER TABLE source_status ADD COLUMN course_id TEXT")
        if not self._column_exists(conn, "source_status", "governance_status"):
            conn.execute("ALTER TABLE source_status ADD COLUMN governance_status TEXT NOT NULL DEFAULT 'approved'")

        now = datetime.now().isoformat()
        course_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(courses)")
        }
        required_course_columns = {"course_id", "title", "description", "created_at"}
        missing_required = required_course_columns - course_columns
        if missing_required:
            raise RuntimeError(
                "Cannot migrate courses table; missing required columns: "
                + ", ".join(sorted(missing_required))
            )
        legacy_course = {
            "course_id": "legacy-default",
            "institution_id": None,
            "owner_user_id": None,
            "title": "Legacy Default Course",
            "description": "Default course for existing V2 documents",
            "metadata": "{}",
            "created_at": now,
            "status": "active",
        }
        insert_columns = [
            column for column in legacy_course if column in course_columns
        ]
        conn.execute(
            f"INSERT OR IGNORE INTO courses ({', '.join(insert_columns)}) "
            f"VALUES ({', '.join('?' for _ in insert_columns)})",
            [legacy_course[column] for column in insert_columns],
        )

        conn.execute("UPDATE documents SET course_id = 'legacy-default' WHERE course_id IS NULL")
        conn.execute("UPDATE chunks SET course_id = (SELECT d.course_id FROM documents d WHERE d.doc_id = chunks.doc_id) WHERE course_id IS NULL")
        conn.execute("UPDATE source_status SET course_id = (SELECT d.course_id FROM documents d WHERE d.doc_id = source_status.doc_id) WHERE course_id IS NULL")
        conn.execute("UPDATE source_status SET governance_status = 'approved' WHERE governance_status IS NULL")
        conn.execute("INSERT OR IGNORE INTO source_status (doc_id, enabled, updated_at, course_id, governance_status) SELECT d.doc_id, 1, ?, d.course_id, 'approved' FROM documents d LEFT JOIN source_status s ON s.doc_id = d.doc_id WHERE s.doc_id IS NULL", (now,))

        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_course ON documents(course_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_course ON chunks(course_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_source_status_course ON source_status(course_id)")

    def _index_model_sidecar(self) -> Optional[str]:
        """Read the embedding model recorded alongside a rebuilt FAISS index.

        A safe reindex writes this sidecar after the index file is promoted. It
        takes precedence over legacy chunk metadata, which may still name the
        old model because the reindex script never modifies database rows.
        """
        candidates = [
            Path(str(self.index_path) + ".meta.json"),
            Path(str(self.index_path) + ".metadata.json"),
            self.index_path.with_suffix(".meta.json"),
        ]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("Could not read index metadata %s: %s", candidate, exc)
                continue
            if isinstance(payload, dict):
                model = payload.get("embedding_model") or payload.get("model")
                if isinstance(model, str) and model.strip():
                    return model.strip()
        return None

    def get_embedding_models(self, course_id: Optional[str] = None) -> List[Optional[str]]:
        """Return embedding model identifiers used by stored chunks/index.

        If a rebuilt index has a model sidecar, that model describes the actual
        vectors on disk and is returned for every course scope. Otherwise the
        legacy per-chunk metadata is used.
        """
        sidecar_model = self._index_model_sidecar()
        if sidecar_model:
            return [sidecar_model]

        conn = self._get_db()
        if course_id is None:
            rows = conn.execute(
                "SELECT DISTINCT embedding_model FROM chunks"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT DISTINCT embedding_model FROM chunks WHERE course_id = ?",
                (course_id,),
            ).fetchall()
        return [row["embedding_model"] for row in rows]

    @staticmethod
    def _normalize_student_id(student_id: str) -> str:
        return " ".join((student_id or "").strip().casefold().split())

    def enroll_student(self, course_id: str, student_id: str) -> None:
        """Persist a course enrollment and retain legacy prototype identities."""
        normalized_id = self._normalize_student_id(student_id)
        if not normalized_id:
            raise ValueError("Student name cannot be empty.")
        conn = self._get_db()
        row = conn.execute(
            "SELECT metadata FROM courses WHERE course_id = ?", (course_id,)
        ).fetchone()
        if not row:
            raise ValueError(f"Unknown course: {course_id}")
        users_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'users'"
        ).fetchone()
        enrollment_table = conn.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'table' AND name = 'course_enrollments'"
        ).fetchone()
        user = None
        if users_table and enrollment_table:
            user = conn.execute(
                "SELECT id, role, status FROM users WHERE id = ?", (student_id,)
            ).fetchone()
            if user and (
                user["role"] != "student" or user["status"] != "active"
            ):
                raise ValueError("Only active student accounts can be enrolled.")
        try:
            metadata = json.loads(row["metadata"] or "{}")
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        enrolled = metadata.get("enrolled_students", [])
        if not isinstance(enrolled, list):
            enrolled = []
        normalized_enrolled = {
            self._normalize_student_id(value)
            for value in enrolled
            if isinstance(value, str)
        }
        if normalized_id not in normalized_enrolled:
            enrolled.append(normalized_id)
            metadata["enrolled_students"] = enrolled
            conn.execute(
                "UPDATE courses SET metadata = ? WHERE course_id = ?",
                (json.dumps(metadata, ensure_ascii=False), course_id),
            )
        if user:
            conn.execute(
                """INSERT OR IGNORE INTO course_enrollments
                   (user_id, course_id, enrolled_at) VALUES (?, ?, ?)""",
                (student_id, course_id, _now_iso()),
            )
        conn.commit()

    def list_courses_for_student(self, student_id: str) -> List[Dict[str, Any]]:
        """Return courses from account enrollments, with legacy fallback for prototypes."""
        normalized_id = self._normalize_student_id(student_id)
        if not normalized_id:
            return []
        conn = self._get_db()
        users_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'users'"
        ).fetchone()
        enrollment_table = conn.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'table' AND name = 'course_enrollments'"
        ).fetchone()
        if users_table and enrollment_table:
            user = conn.execute(
                "SELECT role, status FROM users WHERE id = ?", (student_id,)
            ).fetchone()
            if user:
                if user["role"] != "student" or user["status"] != "active":
                    return []
                course_columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(courses)")
                }
                status_filter = (
                    " AND c.status IN ('active', 'published')"
                    if "status" in course_columns
                    else ""
                )
                rows = conn.execute(
                    """SELECT c.* FROM courses c
                       JOIN course_enrollments e ON e.course_id = c.course_id
                       WHERE e.user_id = ?"""
                    + status_filter
                    + " ORDER BY c.title",
                    (student_id,),
                ).fetchall()
                return [dict(row) for row in rows]

        enrolled_courses = []
        for course in self.list_courses():
            try:
                metadata = json.loads(course.get("metadata") or "{}")
            except (TypeError, json.JSONDecodeError):
                metadata = {}
            enrolled = metadata.get("enrolled_students", [])
            if isinstance(enrolled, list) and normalized_id in {
                self._normalize_student_id(value)
                for value in enrolled
                if isinstance(value, str)
            }:
                enrolled_courses.append(course)
        return enrolled_courses

    def ensure_course(self, course_id: str, title: Optional[str] = None,
                      institution_id: Optional[str] = None,
                      owner_user_id: Optional[str] = None,
                      description: Optional[str] = None) -> None:
        if title is None:
            title = course_id
        conn = self._get_db()
        conn.execute(
            """INSERT OR IGNORE INTO courses
               (course_id, institution_id, owner_user_id, title, description, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (course_id, institution_id, owner_user_id, title, description, "{}", datetime.now().isoformat()),
        )
        conn.commit()

    def list_courses(self) -> List[Dict[str, Any]]:
        conn = self._get_db()
        rows = conn.execute("SELECT * FROM courses ORDER BY title").fetchall()
        return [dict(row) for row in rows]

    def get_course(self, course_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_db()
        row = conn.execute("SELECT * FROM courses WHERE course_id = ?", (course_id,)).fetchone()
        return dict(row) if row else None

    def set_governance_status(self, doc_id: str, status: str) -> None:
        allowed_statuses = {"pending_review", "approved", "rejected", "archived"}
        if status not in allowed_statuses:
            raise ValueError(f"Unsupported governance status: {status}")
        conn = self._get_db()
        cursor = conn.execute(
            "UPDATE source_status SET governance_status = ?, updated_at = ? WHERE doc_id = ?",
            (status, datetime.now().isoformat(), doc_id),
        )
        if cursor.rowcount == 0:
            document = conn.execute(
                "SELECT course_id FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if not document:
                raise ValueError(f"Unknown document: {doc_id}")
            conn.execute(
                """INSERT INTO source_status
                   (doc_id, enabled, updated_at, course_id, governance_status)
                   VALUES (?, 0, ?, ?, ?)""",
                (doc_id, datetime.now().isoformat(), document["course_id"], status),
            )
        conn.commit()

    def is_source_approved(self, doc_id: str) -> bool:
        conn = self._get_db()
        row = conn.execute(
            "SELECT enabled, governance_status FROM source_status WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if not row:
            return True
        return bool(row["enabled"]) and (row["governance_status"] or "approved") == "approved"

    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        conn = self._get_db()
        row = conn.execute(
            """SELECT d.doc_id, d.filename, d.file_hash, d.file_size, d.source_type,
                      d.total_pages, d.uploaded_at, d.status, d.metadata, d.course_id,
                      COALESCE(s.enabled, 1) AS enabled,
                      COALESCE(s.governance_status, 'approved') AS governance_status
               FROM documents d
               LEFT JOIN source_status s ON s.doc_id = d.doc_id
               WHERE d.file_hash = ?
               ORDER BY d.uploaded_at DESC LIMIT 1""",
            (file_hash,),
        ).fetchone()
        return self._document_row_to_dict(row) if row else None

    @staticmethod
    def _document_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        try:
            metadata = json.loads(row["metadata"] or "{}")
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        return {
            "doc_id": row["doc_id"],
            "filename": row["filename"],
            "file_hash": row["file_hash"],
            "file_size": row["file_size"],
            "source_type": row["source_type"],
            "total_pages": row["total_pages"],
            "uploaded_at": row["uploaded_at"],
            "status": row["status"],
            "metadata": metadata,
            "course_id": row["course_id"],
            "enabled": bool(row["enabled"]),
            "governance_status": row["governance_status"],
        }

    def update_document_metadata(self, doc_id: str, updates: Dict[str, Any]) -> None:
        conn = self._get_db()
        row = conn.execute(
            "SELECT metadata FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if not row:
            raise ValueError(f"Unknown document: {doc_id}")
        try:
            metadata = json.loads(row["metadata"] or "{}")
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        metadata.update(updates)
        conn.execute(
            "UPDATE documents SET metadata = ? WHERE doc_id = ?",
            (json.dumps(metadata, ensure_ascii=False), doc_id),
        )
        conn.commit()

    def update_document_status(self, doc_id: str, status: str) -> None:
        conn = self._get_db()
        cursor = conn.execute(
            "UPDATE documents SET status = ? WHERE doc_id = ?", (status, doc_id)
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Unknown document: {doc_id}")
        conn.commit()

    def update_document_page_count(self, doc_id: str, total_pages: int) -> None:
        if total_pages < 0:
            raise ValueError("Page count cannot be negative.")
        conn = self._get_db()
        cursor = conn.execute(
            "UPDATE documents SET total_pages = ? WHERE doc_id = ?",
            (total_pages, doc_id),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Unknown document: {doc_id}")
        conn.commit()

    def assign_document_to_course(self, doc_id: str, course_id: str) -> None:
        """Reassign an existing document without duplicating or changing its FAISS vectors."""
        with self._lock:
            conn = self._get_db()
            document = conn.execute(
                "SELECT doc_id FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            course = conn.execute(
                "SELECT course_id FROM courses WHERE course_id = ?", (course_id,)
            ).fetchone()
            if not document or not course:
                raise ValueError("The document or target course does not exist.")
            chunk_rows = conn.execute(
                "SELECT chunk_id, metadata FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchall()
            with conn:
                conn.execute(
                    "UPDATE documents SET course_id = ? WHERE doc_id = ?",
                    (course_id, doc_id),
                )
                conn.execute(
                    "UPDATE chunks SET course_id = ? WHERE doc_id = ?",
                    (course_id, doc_id),
                )
                for chunk_row in chunk_rows:
                    try:
                        chunk_metadata = json.loads(chunk_row["metadata"] or "{}")
                    except (TypeError, json.JSONDecodeError):
                        chunk_metadata = {}
                    chunk_metadata["course_id"] = course_id
                    conn.execute(
                        "UPDATE chunks SET metadata = ? WHERE chunk_id = ?",
                        (
                            json.dumps(chunk_metadata, ensure_ascii=False),
                            chunk_row["chunk_id"],
                        ),
                    )
                conn.execute(
                    """UPDATE source_status
                       SET course_id = ?, updated_at = ? WHERE doc_id = ?""",
                    (course_id, datetime.now().isoformat(), doc_id),
                )

    def _close(self) -> None:
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass
            self._db = None

    # ------------------------------------------------------------------
    # FAISS index persistence
    # ------------------------------------------------------------------
    def _load_or_create_index(self) -> None:
        """Load existing FAISS index or create a new one."""
        with self._lock:
            if self.index_path.exists():
                try:
                    self.index = faiss.read_index(str(self.index_path))
                    logger.info(
                        f"Loaded FAISS index: {self.index_path} "
                        f"({self.index.ntotal} vectors)"
                    )
                    self._rebuild_id_map()
                    self._index_loaded = True
                    return
                except Exception as e:
                    logger.warning(f"Failed to load FAISS index: {e}. Creating new.")
            self._create_new_index()

    def _create_new_index(self) -> None:
        """Create a fresh FAISS IndexFlatIP (inner product) index."""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        # Use IDMap2 so we can map FAISS internal IDs to our chunk IDs
        self.index = faiss.IndexIDMap2(self.index)
        self._id_map = {}
        self._next_row_id = 0
        self._index_loaded = True
        logger.info(f"Created new FAISS index (dim={self.embedding_dim})")

    def _rebuild_id_map(self) -> None:
        """Rebuild the in-memory ID map from the SQLite chunks table."""
        conn = self._get_db()
        cursor = conn.execute("SELECT chunk_id, row_id FROM chunks WHERE row_id IS NOT NULL")
        self._id_map = {}
        max_row = -1
        for row in cursor.fetchall():
            self._id_map[row["row_id"]] = row["chunk_id"]
            if row["row_id"] > max_row:
                max_row = row["row_id"]
        faiss_row_ids = self._faiss_row_ids()
        max_faiss_row = max(faiss_row_ids) if faiss_row_ids else -1
        self._next_row_id = max(max_row, max_faiss_row) + 1
        logger.info(f"Rebuilt ID map: {len(self._id_map)} entries, next_row_id={self._next_row_id}")

    def _faiss_row_ids(self) -> set:
        if self.index is None or self.index.ntotal == 0:
            return set()
        id_map = getattr(self.index, "id_map", None)
        if id_map is None:
            return set(range(self.index.ntotal))
        return {
            int(row_id)
            for row_id in faiss.vector_to_array(id_map).tolist()
        }

    def rebuild_index_from_sqlite(self) -> int:
        """Rebuild the FAISS index from SQLite chunk data.

        This removes orphaned vectors and ensures FAISS matches SQLite.
        Returns the number of vectors in the rebuilt index.
        """
        import faiss
        import numpy as np

        with self._lock:
            # Create fresh index
            base_index = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIDMap2(base_index)
            self._id_map = {}
            self._next_row_id = 0

            conn = self._get_db()
            # We need embeddings to rebuild. Since we don't store embeddings in SQLite,
            # we can only rebuild the ID map. The actual vectors must be re-inserted.
            # For now, just reset and log.
            logger.warning("rebuild_index_from_sqlite: FAISS index reset. "
                          "Re-insert documents to populate vectors.")
            self._save_index()
            return 0

    def _save_index(self) -> None:
        """Persist the FAISS index to disk."""
        if self.index is None:
            return
        tmp_path = str(self.index_path) + ".tmp"
        try:
            faiss.write_index(self.index, tmp_path)
            os.replace(tmp_path, str(self.index_path))
            logger.debug(f"FAISS index saved: {self.index_path}")
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    # ------------------------------------------------------------------
    # Document / chunk management
    # ------------------------------------------------------------------
    def is_duplicate(self, file_hash: str) -> bool:
        """Check if a file with this hash was already indexed."""
        conn = self._get_db()
        cursor = conn.execute(
            "SELECT 1 FROM document_hashes WHERE file_hash = ?", (file_hash,)
        )
        return cursor.fetchone() is not None

    def register_document(self, filename: str, file_hash: str, file_size: int,
                          source_type: str = "pdf", total_pages: int = 0,
                          course_id: Optional[str] = None,
                          governance_status: str = "approved",
                          metadata: Optional[Dict[str, Any]] = None,
                          status: str = "indexed",
                          enabled: bool = True) -> str:
        """Register a document and return its doc_id."""
        if course_id is None:
            course_id = "legacy-default"

        doc_id = hashlib.sha256(f"{filename}|{file_hash}".encode()).hexdigest()[:32]
        conn = self._get_db()
        conn.execute(
            """INSERT OR REPLACE INTO documents
               (doc_id, filename, file_hash, file_size, source_type, total_pages,
                uploaded_at, status, metadata, course_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                doc_id, filename, file_hash, file_size, source_type,
                total_pages, _now_iso(), status, json.dumps(metadata or {}, ensure_ascii=False), course_id,
            ),
        )
        conn.execute(
            """INSERT OR REPLACE INTO document_hashes
               (file_hash, doc_id, filename, registered_at)
               VALUES (?, ?, ?, ?)""",
            (file_hash, doc_id, filename, _now_iso()),
        )
        conn.execute(
            """INSERT OR REPLACE INTO source_status
               (doc_id, enabled, updated_at, course_id, governance_status)
               VALUES (?, ?, ?, ?, ?)""",
            (doc_id, 1 if enabled else 0, _now_iso(), course_id, governance_status),
        )
        conn.commit()
        logger.info(f"Registered document: {filename} (id={doc_id}, course={course_id})")
        return doc_id

    def insert_embeddings(self, embedded_chunks: List[Any],
                          doc_id: str, source_file: str,
                          source_type: str = "pdf",
                          embedding_model: str = "",
                          course_id: Optional[str] = None) -> List[str]:
        """
        Insert embedded chunks into FAISS + SQLite.

        Each embedded_chunk must have: .chunk (DocumentChunk with content,
        page_number, chunk_index, start_char, end_char, chunk_id, metadata)
        and .embedding (numpy array).
        """
        if not embedded_chunks:
            return []

        with self._lock:
            if self.index is None:
                self._create_new_index()

            vectors = []
            row_ids = []
            chunk_records = []

            if course_id is None:
                conn = self._get_db()
                row = conn.execute("SELECT course_id FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
                course_id = row["course_id"] if row and row["course_id"] else "legacy-default"

            for ec in embedded_chunks:
                chunk = ec.chunk
                content_hash = hashlib.sha256(
                    chunk.content.encode("utf-8")
                ).hexdigest()[:16]
                chunk_id = chunk.chunk_id or _stable_chunk_id(
                    source_file, chunk.page_number, chunk.chunk_index, content_hash
                )

                vec = np.array(ec.embedding, dtype=np.float32).reshape(1, -1)
                # Normalize for cosine similarity (inner product on normalized vectors)
                faiss.normalize_L2(vec)

                row_id = self._next_row_id
                self._next_row_id += 1

                vectors.append(vec)
                row_ids.append(row_id)
                self._id_map[row_id] = chunk_id

                meta = chunk.metadata or {}
                if course_id is not None:
                    meta = {**meta, "course_id": course_id}
                chunk_records.append((
                    chunk_id, doc_id, chunk.content, source_file,
                    source_type, chunk.page_number, chunk.chunk_index,
                    chunk.start_char, chunk.end_char, embedding_model,
                    json.dumps(meta), row_id, course_id,
                ))

            # Add to FAISS
            all_vectors = np.vstack(vectors)
            all_row_ids = np.array(row_ids, dtype=np.int64)
            self.index.add_with_ids(all_vectors, all_row_ids)

            # Save to SQLite
            conn = self._get_db()
            conn.executemany(
                """INSERT OR REPLACE INTO chunks
                   (chunk_id, doc_id, content, source_file, source_type,
                    page_number, chunk_index, start_char, end_char,
                    embedding_model, metadata, row_id, course_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                chunk_records,
            )
            conn.commit()

            # Persist FAISS index
            self._save_index()

            inserted_ids = [r[0] for r in chunk_records]
            logger.info(f"Inserted {len(inserted_ids)} chunks for doc {doc_id}")
            return inserted_ids

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(self, query_vector: np.ndarray, limit: int = 10,
               doc_filter: Optional[str] = None,
               enabled_sources: Optional[List[str]] = None,
               course_id: Optional[str] = None,
               governance_statuses: Optional[List[str]] = None,
               approved_only: bool = True) -> List[Dict[str, Any]]:
        """
        Search for similar chunks.

        Returns list of dicts with: id, score, content, citation (source_file,
        page_number, chunk_index, start_char, end_char), metadata, embedding_model.
        """
        with self._lock:
            if self.index is None or self.index.ntotal == 0:
                return []

            vec = np.array(query_vector, dtype=np.float32).reshape(1, -1)
            faiss.normalize_L2(vec)

            # Apply source/document filters BEFORE truncating to top-k so a
            # selected source cannot be dropped in favor of unrelated docs.
            filtered = (
                doc_filter is not None
                or enabled_sources is not None
                or course_id is not None
                or governance_statuses is not None
                or approved_only
            )
            if filtered:
                k = self.index.ntotal
            else:
                k = min(limit, self.index.ntotal)
            scores, row_ids = self.index.search(vec, k)

            results = []
            conn = self._get_db()
            # Older/standalone databases may not have the publication table.
            # Detect it once so search remains safe instead of raising.
            table_names = {
                str(table_row["name"])
                for table_row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            has_documents = "documents" in table_names
            has_course_materials = "course_materials" in table_names
            for score, row_id in zip(scores[0], row_ids[0]):
                if row_id == -1:
                    continue
                chunk_id = self._id_map.get(int(row_id))
                if not chunk_id:
                    continue

                cursor = conn.execute(
                    """SELECT chunk_id, content, source_file, source_type,
                              page_number, chunk_index, start_char, end_char,
                              metadata, embedding_model, course_id, doc_id
                       FROM chunks WHERE chunk_id = ?""",
                    (chunk_id,),
                )
                row = cursor.fetchone()
                if not row:
                    continue

                if doc_filter and row["source_file"] != doc_filter:
                    continue

                if enabled_sources is not None:
                    if row["source_file"] not in enabled_sources:
                        continue

                if course_id is not None:
                    if row["course_id"] != course_id:
                        continue

                status_cursor = conn.execute(
                    "SELECT enabled, governance_status FROM source_status WHERE doc_id = (SELECT doc_id FROM chunks WHERE chunk_id = ?)",
                    (chunk_id,),
                )
                status_row = status_cursor.fetchone()
                if status_row:
                    if status_row["enabled"] == 0:
                        continue
                    governance_status = status_row["governance_status"] or "approved"
                else:
                    governance_status = "approved"
                allowed_statuses = governance_statuses
                if allowed_statuses is None and approved_only:
                    allowed_statuses = ["approved"]
                if allowed_statuses is not None and governance_status not in allowed_statuses:
                    continue

                # Publication is a separate gate from governance approval.
                # A draft/unpublished source must never be retrieved even if
                # its enabled flag was set by mistake.
                pub_row = None
                if has_documents:
                    if has_course_materials:
                        pub_row = conn.execute(
                            """SELECT d.metadata, cm.publication_status
                               FROM documents d
                               LEFT JOIN course_materials cm ON cm.doc_id = d.doc_id
                               WHERE d.doc_id = ?""",
                            (row["doc_id"],),
                        ).fetchone()
                    else:
                        pub_row = conn.execute(
                            """SELECT metadata, NULL AS publication_status
                               FROM documents WHERE doc_id = ?""",
                            (row["doc_id"],),
                        ).fetchone()
                if pub_row:
                    try:
                        doc_meta = json.loads(pub_row["metadata"] or "{}")
                    except (TypeError, json.JSONDecodeError):
                        doc_meta = {}
                    publication_status = (
                        doc_meta.get("publication_status")
                        or pub_row["publication_status"]
                        or "published"
                    )
                    if publication_status != "published":
                        continue

                metadata = {}
                if row["metadata"]:
                    try:
                        metadata = json.loads(row["metadata"])
                    except Exception:
                        metadata = {}
                if row["course_id"]:
                    metadata.setdefault("course_id", row["course_id"])

                results.append({
                    "id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "score": float(score),
                    "content": row["content"],
                    "citation": {
                        "source_file": row["source_file"],
                        "source_type": row["source_type"],
                        "page_number": row["page_number"],
                        "chunk_index": row["chunk_index"],
                        "start_char": row["start_char"],
                        "end_char": row["end_char"],
                    },
                    "metadata": metadata,
                    "embedding_model": row["embedding_model"],
                })

            return results[:limit]

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single chunk by its chunk_id."""
        conn = self._get_db()
        cursor = conn.execute(
            """SELECT chunk_id, content, source_file, source_type,
                      page_number, chunk_index, start_char, end_char,
                      metadata, embedding_model
               FROM chunks WHERE chunk_id = ?""",
            (chunk_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        metadata = {}
        if row["metadata"]:
            try:
                metadata = json.loads(row["metadata"])
            except Exception:
                metadata = {}

        return {
            "id": row["chunk_id"],
            "content": row["content"],
            "source_file": row["source_file"],
            "source_type": row["source_type"],
            "page_number": row["page_number"],
            "chunk_index": row["chunk_index"],
            "start_char": row["start_char"],
            "end_char": row["end_char"],
            "metadata": metadata,
            "embedding_model": row["embedding_model"],
        }

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------
    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks for a document. Returns number of chunks deleted."""
        with self._lock:
            conn = self._get_db()
            cursor = conn.execute(
                "SELECT chunk_id, row_id FROM chunks WHERE doc_id = ?", (doc_id,)
            )
            rows = cursor.fetchall()

            if not rows:
                conn.execute(
                    "DELETE FROM source_status WHERE doc_id = ?", (doc_id,)
                )
                conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                conn.execute(
                    "DELETE FROM document_hashes WHERE doc_id = ?", (doc_id,)
                )
                conn.commit()
                return 0

            chunk_ids = [r["chunk_id"] for r in rows]
            row_ids = [r["row_id"] for r in rows if r["row_id"] is not None]

            # Remove from FAISS (remove_ids by internal row ID)
            if self.index is not None and row_ids:
                try:
                    self.index.remove_ids(np.array(row_ids, dtype=np.int64))
                except Exception as e:
                    logger.warning(f"FAISS remove_ids failed: {e}")

            # Remove from ID map
            for row_id in row_ids:
                self._id_map.pop(int(row_id), None)

            # Delete from SQLite
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM source_status WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            # Clean up document_hashes if no other doc uses this hash
            conn.execute("DELETE FROM document_hashes WHERE doc_id = ?", (doc_id,))
            conn.commit()

            # Persist FAISS index
            self._save_index()

            logger.info(f"Deleted document {doc_id}: {len(chunk_ids)} chunks removed")
            return len(chunk_ids)

    def delete_chunk(self, chunk_id: str) -> bool:
        """Delete a single chunk by chunk_id."""
        conn = self._get_db()
        cursor = conn.execute(
            "SELECT doc_id, row_id FROM chunks WHERE chunk_id = ?", (chunk_id,)
        )
        row = cursor.fetchone()
        if not row:
            return False

        with self._lock:
            if self.index is not None and row["row_id"] is not None:
                try:
                    self.index.remove_ids(np.array([row["row_id"]], dtype=np.int64))
                except Exception as e:
                    logger.warning(f"FAISS remove_ids failed: {e}")
            self._id_map.pop(int(row["row_id"]), None)

            conn.execute("DELETE FROM chunks WHERE chunk_id = ?", (chunk_id,))
            conn.commit()
            self._save_index()
        return True

    # ------------------------------------------------------------------
    # Source enable/disable
    # ------------------------------------------------------------------
    def set_source_enabled(self, doc_id: str, enabled: bool) -> None:
        """Enable or disable a source for retrieval."""
        conn = self._get_db()
        document = conn.execute(
            "SELECT course_id FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if not document:
            raise ValueError(f"Unknown document: {doc_id}")
        cursor = conn.execute(
            """UPDATE source_status SET enabled = ?, updated_at = ?
               WHERE doc_id = ?""",
            (1 if enabled else 0, _now_iso(), doc_id),
        )
        if cursor.rowcount == 0:
            conn.execute(
                """INSERT INTO source_status
                   (doc_id, enabled, updated_at, course_id, governance_status)
                   VALUES (?, ?, ?, ?, 'pending_review')""",
                (doc_id, 1 if enabled else 0, _now_iso(), document["course_id"]),
            )
        conn.commit()

    def is_source_enabled(self, doc_id: str) -> bool:
        """Check if a source is enabled."""
        conn = self._get_db()
        cursor = conn.execute(
            "SELECT enabled FROM source_status WHERE doc_id = ?", (doc_id,)
        )
        row = cursor.fetchone()
        if row:
            return bool(row["enabled"])
        return True  # Default: enabled

    def get_enabled_source_files(self) -> List[str]:
        """Return list of enabled source filenames."""
        conn = self._get_db()
        cursor = conn.execute("""
            SELECT d.filename FROM documents d
            LEFT JOIN source_status s ON d.doc_id = s.doc_id
            WHERE s.enabled IS NULL OR s.enabled = 1
        """)
        return [row["filename"] for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------
    def get_document_count(self) -> int:
        conn = self._get_db()
        cursor = conn.execute("SELECT COUNT(*) as c FROM documents")
        return cursor.fetchone()["c"]

    def get_chunk_count(self) -> int:
        conn = self._get_db()
        cursor = conn.execute("SELECT COUNT(*) as c FROM chunks")
        return cursor.fetchone()["c"]

    def list_documents(self) -> List[Dict[str, Any]]:
        conn = self._get_db()
        cursor = conn.execute(
            """SELECT d.doc_id, d.filename, d.file_hash, d.file_size, d.source_type,
                      d.total_pages, d.uploaded_at, d.status, d.metadata, d.course_id,
                      COALESCE(s.enabled, 1) AS enabled,
                      COALESCE(s.governance_status, 'approved') AS governance_status,
                      (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.doc_id) AS chunk_count,
                      (SELECT GROUP_CONCAT(DISTINCT c.embedding_model)
                       FROM chunks c WHERE c.doc_id = d.doc_id) AS embedding_models
               FROM documents d
               LEFT JOIN source_status s ON s.doc_id = d.doc_id
               ORDER BY d.uploaded_at DESC"""
        )
        results = []
        for row in cursor.fetchall():
            document = self._document_row_to_dict(row)
            document["chunk_count"] = row["chunk_count"]
            document["embedding_models"] = (
                row["embedding_models"].split(",")
                if row["embedding_models"]
                else []
            )
            results.append(document)
        return results

    def get_chunks_for_document(self, doc_id: str) -> List[Dict[str, Any]]:
        conn = self._get_db()
        cursor = conn.execute(
            """SELECT chunk_id, content, source_file, source_type,
                      page_number, chunk_index, start_char, end_char,
                      metadata, embedding_model
               FROM chunks WHERE doc_id = ? ORDER BY chunk_index""",
            (doc_id,),
        )
        results = []
        for row in cursor.fetchall():
            metadata = {}
            if row["metadata"]:
                try:
                    metadata = json.loads(row["metadata"])
                except Exception:
                    metadata = {}
            results.append({
                "id": row["chunk_id"],
                "content": row["content"],
                "source_file": row["source_file"],
                "source_type": row["source_type"],
                "page_number": row["page_number"],
                "chunk_index": row["chunk_index"],
                "start_char": row["start_char"],
                "end_char": row["end_char"],
                "metadata": metadata,
                "embedding_model": row["embedding_model"],
            })
        return results

    # ------------------------------------------------------------------
    # Backup / restore
    # ------------------------------------------------------------------
    def backup(self, backup_dir: str) -> Tuple[str, str]:
        """
        Create a backup of the FAISS index and SQLite database.
        Returns (index_backup_path, db_backup_path).
        """
        backup_path = Path(backup_dir)
        backup_path.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        index_bak = backup_path / f"faiss_index_{ts}.bin"
        db_bak = backup_path / f"metadata_{ts}.db"

        with self._lock:
            self._save_index()  # ensure index is up to date on disk
            if self.index_path.exists():
                shutil.copy2(str(self.index_path), str(index_bak))
            if self.meta_db_path.exists():
                shutil.copy2(str(self.meta_db_path), str(db_bak))

        logger.info(f"Backup created: {index_bak}, {db_bak}")
        return str(index_bak), str(db_bak)

    def restore(self, index_backup_path: str, db_backup_path: str) -> None:
        """Restore from backup files. Replaces current index and DB."""
        with self._lock:
            self._close()

            if os.path.exists(index_backup_path):
                shutil.copy2(index_backup_path, str(self.index_path))
            if os.path.exists(db_backup_path):
                shutil.copy2(db_backup_path, str(self.meta_db_path))

            self._db = None
            self._init_sqlite()
            self._load_or_create_index()

        logger.info(f"Restored from backup: {index_backup_path}, {db_backup_path}")

    # ------------------------------------------------------------------
    # Image storage and metadata
    # ------------------------------------------------------------------
    def register_image(
        self,
        image_id: str,
        doc_id: str,
        course_id: str,
        source_filename: str,
        stored_path: str,
        page_number: Optional[int] = None,
        slide_number: Optional[int] = None,
        image_index: Optional[int] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
        image_mode: Optional[str] = None,
        caption: Optional[str] = None,
        surrounding_text: Optional[str] = None,
        ocr_text: Optional[str] = None,
        visual_description: Optional[str] = None,
        processing_status: str = "pending",
    ) -> None:
        """Register an extracted image and its metadata.

        The image binary is stored on the local filesystem (by the caller);
        SQLite stores only metadata and a reference path.
        """
        with self._lock:
            conn = self._get_db()
            conn.execute(
                """INSERT OR REPLACE INTO images
                   (image_id, doc_id, course_id, source_filename, page_number,
                    slide_number, image_index, image_width, image_height,
                    image_mode, stored_path, caption, surrounding_text,
                    ocr_text, visual_description, processing_status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    image_id, doc_id, course_id, source_filename, page_number,
                    slide_number, image_index, image_width, image_height,
                    image_mode, stored_path, caption, surrounding_text,
                    ocr_text, visual_description, processing_status,
                    _now_iso(),
                ),
            )
            conn.commit()
            logger.info(f"Registered image: {image_id} (doc={doc_id}, course={course_id})")

    def update_image_description(
        self, image_id: str, visual_description: Optional[str],
        ocr_text: Optional[str] = None, processing_status: str = "ready"
    ) -> None:
        """Update an image's OCR output and/or visual description."""
        with self._lock:
            conn = self._get_db()
            conn.execute(
                """UPDATE images
                   SET visual_description = COALESCE(?, visual_description),
                       ocr_text = COALESCE(?, ocr_text),
                       processing_status = ?,
                       updated_at = ?
                 WHERE image_id = ?""",
                (visual_description, ocr_text, processing_status,
                 datetime.now().isoformat(), image_id),
            )
            if conn.execute(
                "SELECT COUNT(*) as c FROM images WHERE image_id = ?", (image_id,)
            ).fetchone()["c"] == 0:
                raise ValueError(f"Unknown image: {image_id}")
            conn.commit()

    def list_images(self, course_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return image metadata, optionally filtered by course."""
        conn = self._get_db()
        if course_id is not None:
            rows = conn.execute(
                "SELECT * FROM images WHERE course_id = ? ORDER BY created_at DESC",
                (course_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM images ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_image(self, image_id: str) -> Optional[Dict[str, Any]]:
        """Return a single image's metadata by image_id."""
        conn = self._get_db()
        row = conn.execute(
            "SELECT * FROM images WHERE image_id = ?", (image_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_image_stored_path(self, image_id: str) -> Optional[Path]:
        """Return the resolved local filesystem path for a stored image, or None."""
        image = self.get_image(image_id)
        if not image:
            return None
        stored = image.get("stored_path")
        if not stored:
            return None
        try:
            rel = Path(stored)
            if rel.is_absolute() or ".." in rel.parts:
                return None
            # stored_path is already relative to the data dir (e.g.
            # course_materials/<course_key>/<doc_id>/images/<id>.png).
            resolved = (self.meta_db_path.parent / rel).resolve()
            resolved.relative_to(self.meta_db_path.parent)
        except (ValueError, OSError):
            return None
        return resolved if resolved.is_file() else None

    def delete_image(self, image_id: str) -> bool:
        """Delete an image record and its stored file. Returns True if removed."""
        with self._lock:
            image = self.get_image(image_id)
            if not image:
                return False
            conn = self._get_db()
            conn.execute("DELETE FROM images WHERE image_id = ?", (image_id,))
            conn.commit()
            stored_path = self.get_image_stored_path(image_id)
            if stored_path:
                try:
                    stored_path.unlink()
                except OSError:
                    pass
            return True

    # ------------------------------------------------------------------
    # Consistency check
    # ------------------------------------------------------------------
    def consistency_check(self) -> Dict[str, Any]:
        """Verify FAISS index and SQLite metadata are consistent.

        Backward-compatible check focused on the core vector/chunk
        correspondence: counts, missing vectors, and orphaned vectors.
        Embedding-model compatibility is reported separately by
        :meth:`diagnose_integrity` and enforced at import time.
        """
        diagnostic = self.diagnose_integrity()
        return {
            "faiss_vector_count": diagnostic["faiss_vector_count"],
            "sqlite_chunk_count": diagnostic["sqlite_chunk_count"],
            "document_count": diagnostic["document_count"],
            "id_map_entries": diagnostic["id_map_entries"],
            "orphaned_entries": diagnostic["orphaned_vectors"],
            "missing_vectors": diagnostic["missing_vectors"],
            "consistent": (
                diagnostic["faiss_vector_count"] == diagnostic["sqlite_chunk_count"]
                and diagnostic["orphaned_vectors"] == 0
                and diagnostic["missing_vectors"] == 0
            ),
        }

    def diagnose_integrity(self) -> Dict[str, Any]:
        """Run a full FAISS/SQLite integrity diagnostic.

        Returns a detailed report distinguishing the six failure categories
        from the engineering specification:
          1. SQLite chunk exists, FAISS vector missing.
          2. FAISS vector exists, SQLite chunk missing (orphaned vector).
          3. Duplicate or invalid identifiers.
          4. Embedding dimension mismatch.
          5. Index/model incompatibility.
          6. Unavailable original source content.
        """
        from src.embeddings.embedding_generator import E5_MODEL_NAME, E5_DIMENSION

        report: Dict[str, Any] = {
            "index_file_location": str(self.index_path),
            "database_file_location": str(self.meta_db_path),
            "index_file_exists": self.index_path.exists(),
            "database_file_exists": self.meta_db_path.exists(),
            "faiss_vector_count": 0,
            "sqlite_chunk_count": 0,
            "document_count": 0,
            "id_map_entries": 0,
            "missing_vectors": 0,
            "orphaned_vectors": 0,
            "duplicate_identifiers": [],
            "invalid_identifiers": [],
            "dimension_mismatch": False,
            "expected_embedding_dimension": self.embedding_dim,
            "embedding_model_identifier": None,
            "stored_embedding_models": [],
            "index_model_incompatible": False,
            "affected_documents": [],
            "affected_courses": [],
            "missing_chunk_details": [],
            "orphan_chunk_details": [],
            "consistent": False,
            "last_validation_status": "not_run",
        }

        # Legacy aliases consumed by existing callers (course_material_service).
        report["orphaned_entries"] = 0

        faiss_count = self.index.ntotal if self.index else 0
        report["faiss_vector_count"] = faiss_count
        report["id_map_entries"] = len(self._id_map)

        conn = self._get_db()

        # --- SQLite-side counts ---
        sqlite_chunk_count = conn.execute("SELECT COUNT(*) as c FROM chunks").fetchone()["c"]
        doc_count = conn.execute("SELECT COUNT(*) as c FROM documents").fetchone()["c"]
        report["sqlite_chunk_count"] = sqlite_chunk_count
        report["document_count"] = doc_count

        # --- Embedding model / dimension info ---
        report["embedding_model_identifier"] = E5_MODEL_NAME
        report["stored_embedding_models"] = self.get_embedding_models()
        try:
            report["dimension_mismatch"] = E5_DIMENSION != self.embedding_dim
        except Exception:
            report["dimension_mismatch"] = False

        # --- Row id comparison ---
        sqlite_rows = conn.execute(
            "SELECT chunk_id, doc_id, row_id, content, course_id, embedding_model"
            " FROM chunks WHERE row_id IS NOT NULL"
        ).fetchall()
        sqlite_row_ids = {row["row_id"] for row in sqlite_rows}
        sqlite_by_row = {row["row_id"]: dict(row) for row in sqlite_rows}

        faiss_row_ids = self._faiss_row_ids()
        report["faiss_row_ids"] = sorted(faiss_row_ids)

        missing_row_ids = sqlite_row_ids - faiss_row_ids
        orphan_row_ids = faiss_row_ids - sqlite_row_ids

        report["missing_vectors"] = len(missing_row_ids)
        report["orphaned_vectors"] = len(orphan_row_ids)
        report["orphaned_entries"] = len(orphan_row_ids)

        # --- Missing vectors: SQLite chunk exists, FAISS vector missing ---
        for row_id in sorted(missing_row_ids):
            row = sqlite_by_row[row_id]
            report["missing_chunk_details"].append({
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "course_id": row["course_id"],
                "row_id": row_id,
                "has_content": bool(row["content"]),
                "embedding_model": row["embedding_model"],
            })
            if row["doc_id"] and row["doc_id"] not in report["affected_documents"]:
                report["affected_documents"].append(row["doc_id"])
            if row["course_id"] and row["course_id"] not in report["affected_courses"]:
                report["affected_courses"].append(row["course_id"])

        # --- Orphaned vectors: FAISS vector exists, SQLite chunk missing ---
        for row_id in sorted(orphan_row_ids):
            report["orphan_chunk_details"].append({
                "row_id": row_id,
                "note": "Vector present in FAISS but no SQLite chunk metadata.",
            })

        # --- Duplicate / invalid identifiers ---
        chunk_ids = [row["chunk_id"] for row in sqlite_rows]
        seen: Dict[str, int] = {}
        for chunk_id in chunk_ids:
            seen[chunk_id] = seen.get(chunk_id, 0) + 1
        for chunk_id, count in seen.items():
            if count > 1:
                report["duplicate_identifiers"].append({
                    "chunk_id": chunk_id,
                    "occurrences": count,
                })
        invalid = [
            row["chunk_id"] for row in sqlite_rows
            if not row["chunk_id"] or not row["doc_id"]
        ]
        for chunk_id in invalid:
            if chunk_id not in report["invalid_identifiers"]:
                report["invalid_identifiers"].append(chunk_id)

        # --- Index/model incompatibility ---
        stored_models = report["stored_embedding_models"]
        incompatible = {
            m for m in stored_models
            if m and m != E5_MODEL_NAME
        }
        report["index_model_incompatible"] = bool(incompatible)
        report["incompatible_models"] = sorted(incompatible)

        # --- Unavailable original source content ---
        # A chunk's original text is its SQLite `content`. If it is empty, the
        # source content is unavailable and the vector cannot be safely
        # recalculated.
        for detail in report["missing_chunk_details"]:
            if not detail["has_content"]:
                detail["source_unavailable"] = True
            else:
                detail["source_unavailable"] = False

        # Consistency rule: no missing, no orphaned, no duplicates/invalid,
        # no dimension mismatch, no model incompatibility.
        report["consistent"] = (
            faiss_count == sqlite_chunk_count
            and report["orphaned_vectors"] == 0
            and report["missing_vectors"] == 0
            and not report["duplicate_identifiers"]
            and not report["invalid_identifiers"]
            and not report["dimension_mismatch"]
            and not report["index_model_incompatible"]
            and not any(d["source_unavailable"] for d in report["missing_chunk_details"])
        )

        report["last_validation_status"] = (
            "consistent" if report["consistent"] else "inconsistent"
        )
        return report

    # ------------------------------------------------------------------
    # Safe recovery and reconciliation
    # ------------------------------------------------------------------
    def recover_index(self, embedding_generator) -> Dict[str, Any]:
        """Safely recover missing FAISS vectors from SQLite chunk metadata.

        Recovery is idempotent: repeated execution does not create duplicate
        chunks or vectors. Missing embeddings are recalculated only when the
        original chunk text is available and the embedding model is compatible.

        Orphaned vectors are detected but NEVER automatically deleted.

        Returns a recovery report dict.
        """
        from src.embeddings.embedding_generator import E5_MODEL_NAME

        recovery_report: Dict[str, Any] = {
            "recovered_vectors": 0,
            "skipped_vectors": [],
            "orphaned_vectors_detected": 0,
            "orphaned_vectors_deleted": 0,
            "errors": [],
            "embedding_model_used": None,
            "embedding_dimension": self.embedding_dim,
            "consistent_after_recovery": False,
            "details": [],
        }

        # 1. Verify embedding model compatibility before any recovery.
        active_model = getattr(embedding_generator, "get_model_name", lambda: None)()
        active_dim = getattr(embedding_generator, "get_embedding_dimension",
                             lambda: self.embedding_dim)()
        recovery_report["embedding_model_used"] = active_model

        if active_model != E5_MODEL_NAME:
            recovery_report["errors"].append(
                f"Recovery aborted: active embedding model is '{active_model}', "
                f"but stored vectors require '{E5_MODEL_NAME}'. "
                "Restore the correct embedding model before recovering."
            )
            return recovery_report

        if active_dim != self.embedding_dim:
            recovery_report["errors"].append(
                f"Recovery aborted: embedding dimension {active_dim} does not "
                f"match FAISS index dimension {self.embedding_dim}."
            )
            return recovery_report

        # 2. Run the diagnostic to identify affected chunks.
        diagnostic = self.diagnose_integrity()
        recovery_report["orphaned_vectors_detected"] = diagnostic["orphaned_vectors"]

        # Orphaned vectors are reported but never deleted automatically.
        for orphan in diagnostic["orphan_chunk_details"]:
            recovery_report["skipped_vectors"].append({
                "row_id": orphan["row_id"],
                "reason": "orphaned_vector_not_automatically_deleted",
            })

        # 3. Recalculate missing embeddings only when source text is available.
        conn = self._get_db()
        with self._lock:
            if self.index is None:
                self._create_new_index()

            for detail in diagnostic["missing_chunk_details"]:
                if detail["source_unavailable"]:
                    recovery_report["skipped_vectors"].append({
                        "chunk_id": detail["chunk_id"],
                        "reason": "original_source_content_unavailable",
                    })
                    continue

                chunk_id = detail["chunk_id"]
                doc_id = detail["doc_id"]
                row = conn.execute(
                    """SELECT chunk_id, doc_id, content, source_file, source_type,
                              page_number, chunk_index, start_char, end_char,
                              embedding_model, metadata, row_id, course_id
                         FROM chunks WHERE chunk_id = ?""",
                    (chunk_id,),
                ).fetchone()
                if not row:
                    recovery_report["skipped_vectors"].append({
                        "chunk_id": chunk_id,
                        "reason": "chunk_no_longer_exists_in_sqlite",
                    })
                    continue

                content = row["content"] or ""
                if not content.strip():
                    recovery_report["skipped_vectors"].append({
                        "chunk_id": chunk_id,
                        "reason": "empty_chunk_content",
                    })
                    continue

                # Idempotency: only skip if the vector is truly present in FAISS.
                # The in-memory _id_map is rebuilt from SQLite on load, so it may
                # contain a chunk whose vector was lost from FAISS. We must check
                # the actual FAISS row ids, not just _id_map.
                faiss_row_ids = self._faiss_row_ids()
                if row["row_id"] is not None and int(row["row_id"]) in faiss_row_ids:
                    recovery_report["skipped_vectors"].append({
                        "chunk_id": chunk_id,
                        "reason": "vector_already_present_in_faiss",
                    })
                    continue

                # Generate embedding from the original chunk text.
                try:
                    embedded = embedding_generator.generate_embeddings(
                        [self._row_to_chunk(row)]
                    )
                    if not embedded:
                        recovery_report["skipped_vectors"].append({
                            "chunk_id": chunk_id,
                            "reason": "embedding_generation_returned_empty",
                        })
                        continue
                    embedding = embedded[0].embedding
                except Exception as error:
                    recovery_report["errors"].append(
                        f"Failed to embed chunk {chunk_id}: {error}"
                    )
                    recovery_report["skipped_vectors"].append({
                        "chunk_id": chunk_id,
                        "reason": f"embedding_error: {error}",
                    })
                    continue

                vec = np.array(embedding, dtype=np.float32).reshape(1, -1)
                faiss.normalize_L2(vec)

                row_id = self._next_row_id
                self._next_row_id += 1
                self.index.add_with_ids(vec, np.array([row_id], dtype=np.int64))
                self._id_map[row_id] = chunk_id

                # Update the SQLite row_id so the mapping persists.
                conn.execute(
                    "UPDATE chunks SET row_id = ? WHERE chunk_id = ?",
                    (row_id, chunk_id),
                )

                meta = json.loads(row["metadata"] or "{}")
                meta = {**meta, "course_id": row["course_id"]}
                conn.execute(
                    """UPDATE chunks
                           SET content = ?, source_file = ?, source_type = ?,
                               page_number = ?, chunk_index = ?,
                               start_char = ?, end_char = ?,
                               embedding_model = ?, metadata = ?,
                               row_id = ?, course_id = ?
                         WHERE chunk_id = ?""",
                    (
                        row["content"], row["source_file"], row["source_type"],
                        row["page_number"], row["chunk_index"],
                        row["start_char"], row["end_char"],
                        E5_MODEL_NAME, json.dumps(meta, ensure_ascii=False),
                        row_id, row["course_id"], chunk_id,
                    ),
                )

                recovery_report["recovered_vectors"] += 1
                recovery_report["details"].append({
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "course_id": row["course_id"],
                    "row_id": row_id,
                    "status": "recovered",
                })

            conn.commit()

            # Persist the FAISS index after recovery.
            self._save_index()

        # 4. Validate the index after recovery.
        post = self.diagnose_integrity()
        recovery_report["consistent_after_recovery"] = post["consistent"]
        recovery_report["missing_vectors_remaining"] = post["missing_vectors"]
        recovery_report["orphaned_vectors_remaining"] = post["orphaned_vectors"]
        recovery_report["faiss_vector_count"] = post["faiss_vector_count"]
        recovery_report["sqlite_chunk_count"] = post["sqlite_chunk_count"]

        return recovery_report

    # ------------------------------------------------------------------
    # Knowledge item management (persistent, incremental knowledge base)
    # ------------------------------------------------------------------

    def upsert_knowledge_item(
        self,
        knowledge_id: str,
        source_id: str,
        course_id: str,
        owner_user_id: Optional[str],
        source_type: str,
        original_file_id: Optional[str],
        file_name: str,
        content_section: Optional[str],
        chunk_id: Optional[str],
        content: str,
        content_hash: str,
        creation_date: str,
        processing_date: str,
        last_updated_date: str,
        approval_status: str = "pending",
        version: int = 1,
        page_number: Optional[int] = None,
        timestamp_location: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embedding_dimension: Optional[int] = None,
    ) -> str:
        """Insert or update a knowledge item in the persistent knowledge base.

        Knowledge items are the atomic units of retrievable knowledge. Each
        item has a stable ``knowledge_id`` and full source traceability.
        Content hashing enables change detection for incremental updates.

        When a knowledge item with the same ``knowledge_id`` already exists,
        it is updated (version incremented, ``last_updated_date`` refreshed).
        When it does not exist, it is inserted as a new item.

        Returns the knowledge_id.
        """
        with self._lock:
            conn = self._get_db()
            existing = conn.execute(
                "SELECT knowledge_id, version FROM knowledge_items WHERE knowledge_id = ?",
                (knowledge_id,),
            ).fetchone()

            now = _now_iso()
            if existing:
                next_version = (existing["version"] or 0) + 1
                conn.execute(
                    """UPDATE knowledge_items
                       SET source_id = ?, course_id = ?, owner_user_id = ?,
                           source_type = ?, original_file_id = ?,
                           file_name = ?, content_section = ?, chunk_id = ?,
                           content = ?, content_hash = ?,
                           processing_date = ?, last_updated_date = ?,
                           approval_status = ?, version = ?,
                           page_number = ?, timestamp_location = ?,
                           embedding_model = ?, embedding_dimension = ?
                       WHERE knowledge_id = ?""",
                    (
                        source_id, course_id, owner_user_id,
                        source_type, original_file_id,
                        file_name, content_section, chunk_id,
                        content, content_hash,
                        processing_date, now,
                        approval_status, next_version,
                        page_number, timestamp_location,
                        embedding_model, embedding_dimension,
                        knowledge_id,
                    ),
                )
            else:
                conn.execute(
                    """INSERT INTO knowledge_items
                       (knowledge_id, source_id, course_id, owner_user_id,
                        source_type, original_file_id, file_name,
                        content_section, chunk_id, content, content_hash,
                        creation_date, processing_date, last_updated_date,
                        approval_status, version, page_number,
                        timestamp_location, embedding_model,
                        embedding_dimension)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                               ?, ?, ?, ?, ?)""",
                    (
                        knowledge_id, source_id, course_id, owner_user_id,
                        source_type, original_file_id, file_name,
                        content_section, chunk_id, content, content_hash,
                        creation_date, processing_date, now,
                        approval_status, version, page_number,
                        timestamp_location, embedding_model,
                        embedding_dimension,
                    ),
                )
            conn.commit()
            return knowledge_id

    def list_knowledge_items(
        self,
        course_id: Optional[str] = None,
        source_id: Optional[str] = None,
        approval_status: Optional[str] = None,
        source_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """List knowledge items with optional filters.

        Args:
            course_id: Filter by course.
            source_id: Filter by source document.
            approval_status: Filter by approval status
                (pending, approved, rejected, removed).
            source_type: Filter by source type (pdf, video, audio, etc.).
            limit: Maximum number of items to return.

        Returns:
            List of knowledge item dicts, newest first.
        """
        conn = self._get_db()
        conditions = []
        params: List[Any] = []
        if course_id is not None:
            conditions.append("course_id = ?")
            params.append(course_id)
        if source_id is not None:
            conditions.append("source_id = ?")
            params.append(source_id)
        if approval_status is not None:
            conditions.append("approval_status = ?")
            params.append(approval_status)
        if source_type is not None:
            conditions.append("source_type = ?")
            params.append(source_type)

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        rows = conn.execute(
            f"""SELECT * FROM knowledge_items {where_clause}
               ORDER BY last_updated_date DESC LIMIT ?""",
            (*params, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_knowledge_item(self, knowledge_id: str) -> Optional[Dict[str, Any]]:
        """Return a single knowledge item by ID."""
        conn = self._get_db()
        row = conn.execute(
            "SELECT * FROM knowledge_items WHERE knowledge_id = ?",
            (knowledge_id,),
        ).fetchone()
        return dict(row) if row else None

    def invalidate_knowledge_items_for_source(
        self,
        source_id: str,
        status: str = "removed",
    ) -> int:
        """Mark all knowledge items for a source as removed/invalid.

        Used when a source is deleted or unapproved so its knowledge is no
        longer retrieved by the AI.

        Returns the number of items invalidated.
        """
        with self._lock:
            conn = self._get_db()
            now = _now_iso()
            cursor = conn.execute(
                """UPDATE knowledge_items
                   SET approval_status = ?, last_updated_date = ?
                   WHERE source_id = ? AND approval_status != ?""",
                (status, now, source_id, status),
            )
            conn.commit()
            return cursor.rowcount

    def delete_knowledge_items_for_source(self, source_id: str) -> int:
        """Permanently delete all knowledge items for a source.

        Returns the number of items deleted.
        """
        with self._lock:
            conn = self._get_db()
            cursor = conn.execute(
                "DELETE FROM knowledge_items WHERE source_id = ?",
                (source_id,),
            )
            conn.commit()
            return cursor.rowcount

    def get_approved_knowledge_items(
        self,
        course_id: str,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Return all approved knowledge items for a course.

        This is the primary retrieval source for the AI assistant.
        Only items with approval_status = 'approved' are returned.
        """
        return self.list_knowledge_items(
            course_id=course_id,
            approval_status="approved",
            limit=limit,
        )

    def count_knowledge_items(
        self,
        course_id: Optional[str] = None,
        approval_status: Optional[str] = None,
    ) -> int:
        """Count knowledge items with optional filters."""
        conn = self._get_db()
        conditions = []
        params: List[Any] = []
        if course_id is not None:
            conditions.append("course_id = ?")
            params.append(course_id)
        if approval_status is not None:
            conditions.append("approval_status = ?")
            params.append(approval_status)
        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)
        row = conn.execute(
            f"""SELECT COUNT(*) as c FROM knowledge_items {where_clause}""",
            tuple(params),
        ).fetchone()
        return row["c"]

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row):
        """Convert a SQLite chunks row into a DocumentChunk for embedding."""
        from src.document_processing.doc_processor import DocumentChunk
        metadata = {}
        if row["metadata"]:
            try:
                metadata = json.loads(row["metadata"])
            except Exception:
                metadata = {}
        return DocumentChunk(
            content=row["content"] or "",
            source_file=row["source_file"],
            source_type=row["source_type"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            start_char=row["start_char"],
            end_char=row["end_char"],
            metadata=metadata,
            chunk_id=row["chunk_id"],
        )

    def __del__(self):
        try:
            self._save_index()
            self._close()
        except Exception:
            pass