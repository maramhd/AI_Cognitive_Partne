"""Teacher-defined course concept map storage.

A concept map is a small, manual list of course concepts grouped by lecture.
It is the anchor for mapping student evidence to individual concepts:

    Lecture 1 -> "Business Model", "Value Proposition"
    Lecture 2 -> "Customer Segmentation", "Market Validation"

Why manual (vs automatic LLM classification): the prototype must be cheap,
deterministic and explainable. A teacher-maintained list is free to store,
easy to review, and gives every diagnostic conclusion a stable target.

Tables are created lazily with ``CREATE TABLE IF NOT EXISTS`` (the same
pattern used by the rest of the project - no migration framework entry is
needed and no existing data is modified).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_MAX_CONCEPTS_PER_COURSE = 200
_MAX_KEYWORDS = 20


def ensure_concept_map_tables(db_path: str) -> None:
    """Create the course concept map and its optional learning criteria."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS course_concepts (
                concept_id   TEXT PRIMARY KEY,
                course_id    TEXT NOT NULL,
                lecture_label TEXT NOT NULL,
                concept_name TEXT NOT NULL,
                keywords     TEXT NOT NULL DEFAULT '[]',
                sort_order   INTEGER NOT NULL DEFAULT 0,
                created_by   TEXT,
                created_at   TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_course_concepts_course "
            "ON course_concepts(course_id)"
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS course_concept_criteria (
                concept_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                learning_criterion TEXT NOT NULL DEFAULT ''
            )"""
        )
        conn.commit()


def _normalize_keywords(keywords: Optional[Any]) -> List[str]:
    if keywords is None:
        return []
    if isinstance(keywords, str):
        try:
            parsed = json.loads(keywords)
        except Exception:
            parsed = [k for k in keywords.split(",")]
    else:
        parsed = list(keywords)
    cleaned: List[str] = []
    for item in parsed:
        text = str(item).strip().lower()
        if text and text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= _MAX_KEYWORDS:
            break
    return cleaned


def set_concept(
    db_path: str,
    course_id: str,
    lecture_label: str,
    concept_name: str,
    keywords: Optional[Any] = None,
    created_by: Optional[str] = None,
    concept_id: Optional[str] = None,
    sort_order: int = 0,
    learning_criterion: Optional[str] = None,
) -> str:
    """Insert (or update) one concept. Returns the concept id."""
    if not course_id or not str(course_id).strip():
        raise ValueError("course_id is required")
    if not lecture_label or not str(lecture_label).strip():
        raise ValueError("lecture_label is required")
    if not concept_name or not str(concept_name).strip():
        raise ValueError("concept_name is required")

    ensure_concept_map_tables(db_path)
    cid = concept_id or f"c_{uuid.uuid4().hex[:10]}"
    now = datetime.now().isoformat(timespec="seconds")
    payload = json.dumps(_normalize_keywords(keywords), ensure_ascii=False)

    with sqlite3.connect(db_path) as conn:
        existing = conn.execute(
            "SELECT concept_id FROM course_concepts WHERE course_id = ? AND concept_id = ?",
            (course_id, cid),
        ).fetchone()
        if existing:
            conn.execute(
                """UPDATE course_concepts
                   SET lecture_label = ?, concept_name = ?, keywords = ?
                   WHERE course_id = ? AND concept_id = ?""",
                (str(lecture_label).strip(), str(concept_name).strip(), payload,
                 course_id, cid),
            )
        else:
            count = conn.execute(
                "SELECT COUNT(*) FROM course_concepts WHERE course_id = ?",
                (course_id,),
            ).fetchone()[0]
            if count >= _MAX_CONCEPTS_PER_COURSE:
                raise ValueError("Concept map limit reached for this course")
            next_order = sort_order or (count + 1)
            conn.execute(
                """INSERT INTO course_concepts
                   (concept_id, course_id, lecture_label, concept_name,
                    keywords, sort_order, created_by, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (cid, course_id, str(lecture_label).strip(),
                 str(concept_name).strip(), payload, int(next_order),
                 created_by or "", now),
            )
        if learning_criterion is not None:
            conn.execute(
                """INSERT INTO course_concept_criteria
                   (concept_id, course_id, learning_criterion)
                   VALUES (?, ?, ?)
                   ON CONFLICT(concept_id) DO UPDATE SET
                       course_id = excluded.course_id,
                       learning_criterion = excluded.learning_criterion""",
                (cid, course_id, str(learning_criterion).strip()[:2000]),
            )
        conn.commit()
    return cid


def list_concepts(db_path: str, course_id: str) -> List[Dict[str, Any]]:
    """Return the concept map for a course ordered by lecture/sort order."""
    ensure_concept_map_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT c.*, COALESCE(d.learning_criterion, '') AS learning_criterion
               FROM course_concepts c
               LEFT JOIN course_concept_criteria d
                 ON d.concept_id = c.concept_id AND d.course_id = c.course_id
               WHERE c.course_id = ?
               ORDER BY c.sort_order, c.lecture_label, c.concept_name""",
            (course_id,),
        ).fetchall()
    result: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["keywords"] = _normalize_keywords(item.get("keywords"))
        result.append(item)
    return result


def delete_concept(db_path: str, course_id: str, concept_id: str) -> bool:
    """Delete one concept from a course map. Returns True when removed."""
    ensure_concept_map_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "DELETE FROM course_concept_criteria WHERE course_id = ? AND concept_id = ?",
            (course_id, concept_id),
        )
        cur = conn.execute(
            "DELETE FROM course_concepts WHERE course_id = ? AND concept_id = ?",
            (course_id, concept_id),
        )
        conn.commit()
        return cur.rowcount == 1
