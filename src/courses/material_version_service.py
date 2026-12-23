"""Per-material version history for course materials.

The ``material_versions`` table already exists in both the production and
the demo schema but was never written to, so a replaced material lost its
version trail. This module records one row per stored file version and
groups rows of the same *lineage* (the chain of documents linked by the
existing ``metadata.superseded_by`` pointer) so a teacher can see v1, v2, …
for a material that has been replaced.

Everything is additive: ``CREATE TABLE IF NOT EXISTS`` plus guarded
``ALTER TABLE`` column additions, exactly like
``knowledge_version_service``. Rows are never deleted — deleting a material
keeps its version history as an audit record.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.core.database import connect
from src.core.exceptions import AuthorizationError, NotFoundError

logger = logging.getLogger(__name__)


def ensure_material_version_tables(db_path: str) -> None:
    """Create/extend ``material_versions`` without altering existing rows.

    Safe to call repeatedly: only ``CREATE TABLE IF NOT EXISTS``, guarded
    ``ALTER TABLE`` additions, and index creation.
    """
    conn = connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS material_versions (
                version_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                version_number INTEGER NOT NULL,
                filename TEXT,
                file_hash TEXT,
                uploaded_at TEXT,
                changelog TEXT
            )
            """
        )
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(material_versions)")
        }
        # Additive lineage/course columns: older databases are upgraded in
        # place; no existing row is rewritten.
        if "lineage_id" not in columns:
            conn.execute(
                "ALTER TABLE material_versions ADD COLUMN lineage_id TEXT"
            )
        if "course_id" not in columns:
            conn.execute(
                "ALTER TABLE material_versions ADD COLUMN course_id TEXT"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_material_versions_lineage "
            "ON material_versions(lineage_id, version_number)"
        )
        conn.commit()
    finally:
        conn.close()


def resolve_lineage_id(db_path: str, doc_id: str) -> str:
    """Return the lineage root for ``doc_id`` (its own id when new)."""
    ensure_material_version_tables(db_path)
    conn = connect(db_path)
    try:
        row = conn.execute(
            """SELECT lineage_id FROM material_versions
               WHERE doc_id = ? ORDER BY version_number DESC LIMIT 1""",
            (doc_id,),
        ).fetchone()
    finally:
        conn.close()
    if row and row["lineage_id"]:
        return str(row["lineage_id"])
    return doc_id


def record_material_version(
    db_path: str,
    doc_id: str,
    filename: str,
    file_hash: str,
    changelog: str,
    *,
    course_id: Optional[str] = None,
    lineage_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Append one version row for a stored material file.

    Args:
        db_path: SQLite database path.
        doc_id: Document the file version belongs to.
        filename: Stored filename at the time of the version.
        file_hash: SHA-256 of the stored bytes.
        changelog: Why this version exists (upload, replacement, …).
        course_id: Optional course scope recorded with the row.
        lineage_id: Version chain root. Defaults to the lineage already
            recorded for ``doc_id``, or ``doc_id`` itself for a new chain.

    Returns:
        The inserted version row as a dict.
    """
    ensure_material_version_tables(db_path)
    lineage = lineage_id or resolve_lineage_id(db_path, doc_id)
    conn = connect(db_path)
    try:
        row = conn.execute(
            """SELECT COALESCE(MAX(version_number), 0) AS max_version
               FROM material_versions
               WHERE lineage_id = ? OR (lineage_id IS NULL AND doc_id = ?)""",
            (lineage, lineage),
        ).fetchone()
        next_version = int(row["max_version"] or 0) + 1
        version_id = str(uuid.uuid4())
        now = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            """INSERT INTO material_versions
               (version_id, doc_id, version_number, filename, file_hash,
                uploaded_at, changelog, lineage_id, course_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                version_id,
                doc_id,
                next_version,
                filename,
                file_hash,
                now,
                changelog,
                lineage,
                course_id,
            ),
        )
        conn.commit()
        return {
            "version_id": version_id,
            "doc_id": doc_id,
            "version_number": next_version,
            "filename": filename,
            "file_hash": file_hash,
            "uploaded_at": now,
            "changelog": changelog,
            "lineage_id": lineage,
            "course_id": course_id,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_material_versions(
    db_path: str, doc_id: str, course_id: Optional[str] = None
) -> List[Dict[str, Any]]:
    """List every recorded version of a material, oldest first.

    When ``course_id`` is supplied the material must currently belong to
    that course, which keeps version history as course-scoped as every other
    material read path.
    """
    ensure_material_version_tables(db_path)
    conn = connect(db_path)
    try:
        if course_id is not None:
            row = conn.execute(
                "SELECT course_id FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if not row:
                raise NotFoundError(
                    f"Unknown material: {doc_id}", code="material_not_found"
                )
            if row["course_id"] != course_id:
                raise AuthorizationError(
                    "The material does not belong to this course.",
                    code="material_course_mismatch",
                )
        lineage = resolve_lineage_id(db_path, doc_id)
        rows = conn.execute(
            """SELECT * FROM material_versions
               WHERE lineage_id = ? OR (lineage_id IS NULL AND doc_id = ?)
               ORDER BY version_number ASC, uploaded_at ASC""",
            (lineage, lineage),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def current_version_number(db_path: str, doc_id: str) -> int:
    """Highest recorded version number for a material (0 when none)."""
    versions = list_material_versions(db_path, doc_id)
    if not versions:
        return 0
    return int(max(int(item["version_number"]) for item in versions))
