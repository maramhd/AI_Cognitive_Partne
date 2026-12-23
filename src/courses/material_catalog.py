"""Teaching and Methodological Package (УМК) content catalog and inventory.

Defines the canonical content categories a complete course package is
expected to contain, the lecture / practical-session classification of
individual materials, and the inventory that reports which categories are
present in a course and which are still missing.

Design rules
------------
* Classification lives in ``documents.metadata`` — the same place the
  existing ``publication_status`` flag already lives — and is mirrored into
  the dashboard-facing ``course_materials`` table so reporting queries can
  read it without JSON parsing.
* Category writes are authorised with the same course-manager rule used by
  course structure management (course owner or administrator).
* Every number produced by :func:`build_material_inventory` is derived from
  stored rows. Nothing in this module creates, infers, or fabricates course
  content, and a category without materials is always reported as missing.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.core.database import connect
from src.core.exceptions import AuthorizationError, NotFoundError, ValidationError
from src.courses.course_structure_service import assert_course_manager

logger = logging.getLogger(__name__)

# Bucket used when a material carries no category at all.
UNCATEGORIZED = "uncategorized"

#: Canonical УМК content categories, in package order.
#:
#: Every entry is required for a complete Practical Entrepreneurship
#: package; the inventory reports a required category as *missing* when no
#: material of the course carries it.
MATERIAL_CATEGORIES: Dict[str, Dict[str, Any]] = {
    "text_material": {
        "label": "Text material",
        "description": (
            "Lecture notes, presentations, chapters and other reading texts."
        ),
        "required": True,
    },
    "methodological_guide": {
        "label": "Methodological guide",
        "description": (
            "Teacher guidance on how the course material is delivered, "
            "practised and assessed."
        ),
        "required": True,
    },
    "recommendations": {
        "label": "Recommendations",
        "description": (
            "Study recommendations, sequencing advice and preparation tips "
            "for students."
        ),
        "required": True,
    },
    "worked_example": {
        "label": "Worked assignment example",
        "description": (
            "Fully worked examples of assignments together with the expected "
            "answer."
        ),
        "required": True,
    },
    "learning_resource": {
        "label": "Learning resource",
        "description": (
            "Additional resources: reference sheets, glossaries, video links "
            "and other supporting material."
        ),
        "required": True,
    },
}

CATEGORY_ORDER: List[str] = list(MATERIAL_CATEGORIES)

#: How a material relates to a teaching session.
MATERIAL_SESSION_TYPES: Dict[str, str] = {
    "lecture": "Lecture",
    "practical": "Practical session",
    "general": "Not session-specific",
}

DEFAULT_SESSION_TYPE = "general"

MAX_TOPIC_LENGTH = 200
MAX_DESCRIPTION_LENGTH = 2000

# Metadata keys written by this module.
KEY_CATEGORY = "material_category"
KEY_SESSION_TYPE = "material_session_type"
KEY_TOPIC = "topic"
KEY_DESCRIPTION = "description"


# ---------------------------------------------------------------------------
# Labels and normalisation
# ---------------------------------------------------------------------------

def category_label(category: Optional[str]) -> str:
    """Human-readable label for a category id (falls back to the raw id)."""
    if not category:
        return "Uncategorised"
    entry = MATERIAL_CATEGORIES.get(category)
    return str(entry["label"]) if entry else str(category)


def session_type_label(session_type: Optional[str]) -> str:
    """Human-readable label for a session type id."""
    if not session_type:
        return MATERIAL_SESSION_TYPES[DEFAULT_SESSION_TYPE]
    return MATERIAL_SESSION_TYPES.get(session_type, str(session_type))


def category_of(metadata: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Return the stored category id, or ``None`` when it is not set."""
    if not metadata:
        return None
    value = str(metadata.get(KEY_CATEGORY) or "").strip()
    return value or None


def session_type_of(metadata: Optional[Mapping[str, Any]]) -> str:
    """Return the stored session type, defaulting to ``general``."""
    value = str((metadata or {}).get(KEY_SESSION_TYPE) or "").strip()
    if value in MATERIAL_SESSION_TYPES:
        return value
    return DEFAULT_SESSION_TYPE


def is_student_visible(document: Mapping[str, Any]) -> bool:
    """True when a material satisfies the student-visibility rules.

    Mirrors ``CourseMaterialService.list_student_materials``: the material
    must be processed, approved, enabled and explicitly published. File
    existence is checked separately by the service, so this helper only
    reports the governance/publication side.
    """
    if document.get("status") != "ready":
        return False
    if document.get("governance_status") != "approved":
        return False
    if not document.get("enabled"):
        return False
    metadata = document.get("metadata") or {}
    publication = metadata.get("publication_status")
    if publication is None:
        publication = document.get("_publication_status")
    if publication:
        return publication == "published"
    # Legacy records without any publication flag stay visible so existing
    # data is not silently hidden (same rule as CourseMaterialService).
    return True


# ---------------------------------------------------------------------------
# Classification persistence
# ---------------------------------------------------------------------------

def _load_metadata(raw: Any) -> Dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def get_material_classification(db_path: str, doc_id: str) -> Dict[str, Any]:
    """Read the stored classification of a material (read-only)."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT course_id, metadata FROM documents WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        raise NotFoundError(f"Unknown material: {doc_id}", code="material_not_found")
    metadata = _load_metadata(row["metadata"])
    category = category_of(metadata)
    session_type = session_type_of(metadata)
    return {
        "doc_id": doc_id,
        "course_id": row["course_id"],
        "category": category,
        "category_label": category_label(category),
        "session_type": session_type,
        "session_type_label": session_type_label(session_type),
        "topic": str(metadata.get(KEY_TOPIC) or ""),
        "description": str(metadata.get(KEY_DESCRIPTION) or ""),
        "is_categorized": category is not None,
    }


def set_material_classification(
    db_path: str,
    actor_id: str,
    course_id: str,
    doc_id: str,
    *,
    category: Optional[str] = None,
    session_type: Optional[str] = None,
    topic: Optional[str] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    """Store the УМК classification of one course material.

    Only the keyword arguments that are not ``None`` are updated, so callers
    can patch a single field. An empty ``category`` clears the classification
    (the material then counts as uncategorised). The material must belong to
    ``course_id`` and the actor must be the course owner or an administrator.

    Raises:
        ValidationError: Unknown category/session type or over-long text.
        AuthorizationError: Actor may not manage the course, or the material
            belongs to a different course.
        NotFoundError: Unknown course or material.
    """
    if category is not None and category and category not in MATERIAL_CATEGORIES:
        raise ValidationError(
            f"Unknown material category: {category}",
            code="unknown_material_category",
        )
    if session_type is not None and session_type not in MATERIAL_SESSION_TYPES:
        raise ValidationError(
            f"Unknown material session type: {session_type}",
            code="unknown_material_session_type",
        )

    topic_value = (
        None if topic is None else str(topic).strip()[:MAX_TOPIC_LENGTH]
    )
    description_value = (
        None
        if description is None
        else str(description).strip()[:MAX_DESCRIPTION_LENGTH]
    )

    # Authorisation first: same course-manager rule as structure management.
    assert_course_manager(db_path, actor_id, course_id)

    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT course_id, metadata FROM documents WHERE doc_id = ?",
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

        metadata = _load_metadata(row["metadata"])
        updates: Dict[str, Any] = {}
        if category is not None:
            updates[KEY_CATEGORY] = category
        if session_type is not None:
            updates[KEY_SESSION_TYPE] = session_type
        if topic_value is not None:
            updates[KEY_TOPIC] = topic_value
        if description_value is not None:
            updates[KEY_DESCRIPTION] = description_value
        metadata.update(updates)

        payload = json.dumps(metadata, ensure_ascii=False)
        conn.execute(
            "UPDATE documents SET metadata = ? WHERE doc_id = ?",
            (payload, doc_id),
        )
        # Mirror into the dashboard-facing table when its columns exist
        # (schema creation paths differ; never fail classification on an
        # older/partial table shape).
        table = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name = 'course_materials'"
        ).fetchone()
        if table:
            available = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(course_materials)"
                ).fetchall()
            }
            mirror_updates = {
                "topic": str(metadata.get(KEY_TOPIC) or "") or None,
                "description": str(metadata.get(KEY_DESCRIPTION) or "") or None,
                "metadata": payload,
            }
            assignable = [
                column for column in mirror_updates if column in available
            ]
            if assignable:
                assignments = ", ".join(
                    f"{column} = ?" for column in assignable
                )
                conn.execute(
                    f"UPDATE course_materials SET {assignments} "
                    "WHERE doc_id = ? AND course_id = ?",
                    (
                        *[mirror_updates[column] for column in assignable],
                        doc_id,
                        course_id,
                    ),
                )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return get_material_classification(db_path, doc_id)


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

def _publication_status(document: Mapping[str, Any]) -> str:
    metadata = document.get("metadata") or {}
    value = metadata.get("publication_status")
    if value is None:
        value = document.get("_publication_status")
    return str(value or "draft")


def _state_bucket(document: Mapping[str, Any]) -> str:
    """Coarse lifecycle bucket used by the inventory counters."""
    if document.get("status") in {"processing", "processing_error"}:
        return "processing"
    if document.get("governance_status") == "rejected":
        return "rejected"
    if document.get("governance_status") != "approved":
        return "pending_review"
    if _publication_status(document) != "published":
        return "approved_not_published"
    return "published"


def build_material_inventory(
    course_id: str,
    documents: Sequence[Mapping[str, Any]],
    *,
    course_title: str = "",
    structure: Optional[Sequence[Mapping[str, Any]]] = None,
    material_links: Optional[Mapping[str, Mapping[str, Any]]] = None,
    published_doc_ids: Optional[Any] = None,
) -> Dict[str, Any]:
    """Summarise a course package: which УМК categories exist and which do not.

    Args:
        course_id: Course the inventory belongs to. Materials whose
            ``course_id`` differs are excluded, so the result is always
            course-scoped even when a wider document list is passed in.
        documents: Material records for the course (see
            ``CourseMaterialService.list_course_materials``).
        course_title: Optional display title.
        structure: Course units/lessons as returned by
            ``list_course_structure_for_student``.
        material_links: ``doc_id -> placement`` map from
            ``list_material_links_for_student``.
        published_doc_ids: Optional pre-computed set of student-visible
            document ids. When omitted the visibility rules are applied to
            each record directly.

    Returns:
        A JSON-serialisable inventory. No content is created or inferred;
        categories without materials are reported as missing.
    """
    scoped = [
        dict(document)
        for document in documents
        if str(document.get("course_id") or "") == str(course_id)
    ]
    links: Dict[str, Dict[str, Any]] = {
        str(key): dict(value) for key, value in (material_links or {}).items()
    }
    ordered_structure = [dict(unit) for unit in (structure or [])]

    module_count = len(ordered_structure)
    topic_count = sum(
        len(unit.get("lessons") or []) for unit in ordered_structure
    )

    buckets: Dict[str, List[Dict[str, Any]]] = {
        key: [] for key in CATEGORY_ORDER
    }
    uncategorized: List[Dict[str, Any]] = []
    unrecognized: Dict[str, int] = {}
    published_ids = set(published_doc_ids) if published_doc_ids is not None else None

    for document in scoped:
        metadata = document.get("metadata") or {}
        doc_id = str(document.get("doc_id") or "")
        visible = (
            doc_id in published_ids
            if published_ids is not None
            else is_student_visible(document)
        )
        placement = links.get(doc_id) or {}
        entry = {
            "doc_id": doc_id,
            "filename": str(document.get("filename") or ""),
            "session_type": session_type_of(metadata),
            "session_type_label": session_type_label(session_type_of(metadata)),
            "processing_status": str(document.get("status") or ""),
            "governance_status": str(document.get("governance_status") or ""),
            "publication_status": _publication_status(document),
            "state": _state_bucket(document),
            "student_visible": bool(visible),
            "unit_id": placement.get("unit_id"),
            "lesson_id": placement.get("lesson_id"),
            "display_name": str(placement.get("display_name") or ""),
            "placed": bool(placement.get("unit_id") or placement.get("lesson_id")),
        }
        category = category_of(metadata)
        if category is None:
            uncategorized.append(entry)
        elif category in buckets:
            buckets[category].append(entry)
        else:
            unrecognized[category] = unrecognized.get(category, 0) + 1

    categories: List[Dict[str, Any]] = []
    missing_categories: List[str] = []
    publication_gaps: List[str] = []
    available_categories: List[str] = []

    for key in CATEGORY_ORDER:
        spec = MATERIAL_CATEGORIES[key]
        entries = buckets[key]
        visible_count = sum(1 for entry in entries if entry["student_visible"])
        by_session = {
            session_id: sum(
                1 for entry in entries if entry["session_type"] == session_id
            )
            for session_id in MATERIAL_SESSION_TYPES
        }
        states: Dict[str, int] = {}
        for entry in entries:
            states[entry["state"]] = states.get(entry["state"], 0) + 1
        missing = not entries
        record = {
            "category": key,
            "label": spec["label"],
            "description": spec["description"],
            "required": bool(spec["required"]),
            "total": len(entries),
            "student_visible": visible_count,
            "missing": missing,
            "availability": "missing" if missing else "available",
            "by_session": by_session,
            "states": states,
            "materials": entries,
        }
        categories.append(record)
        if missing and spec["required"]:
            missing_categories.append(key)
        if not missing:
            available_categories.append(key)
            if visible_count == 0:
                publication_gaps.append(key)

    required_count = sum(
        1 for spec in MATERIAL_CATEGORIES.values() if spec["required"]
    )
    covered_required = required_count - len(missing_categories)
    placed_count = sum(1 for entry in _all_entries(buckets, uncategorized)
                       if entry["placed"])

    inventory: Dict[str, Any] = {
        "course_id": str(course_id),
        "course_title": str(course_title or ""),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "material_count": len(scoped),
        "student_visible_count": sum(
            1 for entry in _all_entries(buckets, uncategorized)
            if entry["student_visible"]
        ),
        "module_count": module_count,
        "topic_count": topic_count,
        "placed_count": placed_count,
        "unplaced_count": len(scoped) - placed_count,
        "uncategorized_count": len(uncategorized),
        "uncategorized_materials": uncategorized,
        "unrecognized_categories": unrecognized,
        "categories": categories,
        "required_category_count": required_count,
        "covered_required_count": covered_required,
        "missing_categories": missing_categories,
        "available_categories": available_categories,
        "publication_gaps": publication_gaps,
        "is_complete": not missing_categories,
        "coverage_ratio": (
            round(covered_required / required_count, 4)
            if required_count
            else 0.0
        ),
    }
    return inventory


def _all_entries(
    buckets: Mapping[str, Sequence[Mapping[str, Any]]],
    uncategorized: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    entries: List[Mapping[str, Any]] = []
    for bucket in buckets.values():
        entries.extend(bucket)
    entries.extend(uncategorized)
    return entries


def load_course_inventory(
    db_path: str,
    course_id: str,
    documents: Sequence[Mapping[str, Any]],
    *,
    course_title: str = "",
    published_doc_ids: Optional[Any] = None,
) -> Dict[str, Any]:
    """Read structure/placement for a course and build its inventory.

    Uses the read-only structure helpers, so enrolled students and the
    teacher see the same course outline.
    """
    from src.courses.course_structure_service import (
        list_course_structure_for_student,
        list_material_links_for_student,
    )

    structure = list_course_structure_for_student(db_path, course_id)
    links = list_material_links_for_student(db_path, course_id)
    return build_material_inventory(
        course_id,
        documents,
        course_title=course_title,
        structure=structure,
        material_links=links,
        published_doc_ids=published_doc_ids,
    )
