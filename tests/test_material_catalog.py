"""Tests for the УМК material catalog: classification, inventory, visibility.

Covers the verified gaps added for the Practical Entrepreneurship course
materials management:
  * content-category / session-type / topic / description classification,
  * owner-vs-administrator authorisation for classification writes,
  * the course-package inventory that reports available vs missing content
    categories without ever fabricating content,
  * student-visibility rules used by the inventory,
  * integration with CourseMaterialService (classify -> replace keeps the
    classification, inventory counts only real materials).
"""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from src.core.exceptions import AuthorizationError, NotFoundError, ValidationError
from src.courses.course_material_service import CourseMaterialService
from src.courses.course_structure_service import (
    create_unit,
    ensure_course_structure_tables,
    save_lesson,
    save_material_link,
)
from src.courses.material_catalog import (
    CATEGORY_ORDER,
    MATERIAL_CATEGORIES,
    build_material_inventory,
    category_label,
    get_material_classification,
    is_student_visible,
    load_course_inventory,
    set_material_classification,
)
from src.document_processing.doc_processor import DocumentChunk
from src.embeddings.embedding_generator import EmbeddedChunk
from src.vector_database.faiss_vector_db import FAISSVectorStore


# ---------------------------------------------------------------------------
# Lightweight service doubles (same pattern as test_material_rename_replace)
# ---------------------------------------------------------------------------

class _TextProcessor:
    def process_document(self, file_path):
        content = Path(file_path).read_text(encoding="utf-8")
        return [
            DocumentChunk(
                content=content,
                source_file=Path(file_path).name,
                source_type="txt",
                chunk_index=0,
            )
        ]


class _Embeddings:
    embedding_model = "test-embedding"

    def get_model_name(self):
        return self.embedding_model

    def get_embedding_dimension(self):
        return 16

    def generate_embeddings(self, chunks):
        return [
            EmbeddedChunk(
                chunk=chunk,
                embedding=np.ones(16, dtype=np.float32),
                embedding_model=self.embedding_model,
            )
            for chunk in chunks
        ]


def _service(data_dir):
    embeddings = _Embeddings()
    store = FAISSVectorStore(
        index_path=str(data_dir / "faiss.index"),
        meta_db_path=str(data_dir / "memory.db"),
        embedding_dim=embeddings.get_embedding_dimension(),
    )
    service = CourseMaterialService(
        vector_store=store,
        embedding_generator=embeddings,
        data_dir=str(data_dir),
        document_processor=_TextProcessor(),
    )
    return store, service


def _ensure_actor(store):
    """The FAISS schema has no users table; add the one row the
    course-manager check needs (administrator bypasses owner matching)."""
    with sqlite3.connect(store.meta_db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS users "
            "(id TEXT PRIMARY KEY, role TEXT NOT NULL, status TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO users VALUES ('admin-1', "
            "'administrator', 'active')"
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Plain-SQLite fixtures for the pure catalog functions
# ---------------------------------------------------------------------------

@pytest.fixture()
def catalog_db(tmp_path):
    path = str(tmp_path / "catalog.db")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE users (
            id TEXT PRIMARY KEY, role TEXT NOT NULL, status TEXT NOT NULL
        );
        CREATE TABLE courses (
            course_id TEXT PRIMARY KEY, owner_user_id TEXT, title TEXT
        );
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            course_id TEXT NOT NULL,
            filename TEXT,
            status TEXT DEFAULT 'ready',
            governance_status TEXT DEFAULT 'approved',
            metadata TEXT
        );
        CREATE TABLE course_materials (
            doc_id TEXT PRIMARY KEY,
            course_id TEXT NOT NULL,
            filename TEXT,
            topic TEXT,
            description TEXT,
            metadata TEXT
        );
        INSERT INTO users VALUES ('teacher-1', 'teacher', 'active');
        INSERT INTO users VALUES ('teacher-2', 'teacher', 'active');
        INSERT INTO users VALUES ('admin-1', 'administrator', 'active');
        INSERT INTO courses VALUES ('course-1', 'teacher-1', 'Course One');
        INSERT INTO courses VALUES ('course-2', 'teacher-2', 'Course Two');
        INSERT INTO documents (doc_id, course_id, filename)
        VALUES ('doc-1', 'course-1', 'notes.txt');
        INSERT INTO documents (doc_id, course_id, filename)
        VALUES ('doc-2', 'course-1', 'guide.txt');
        INSERT INTO documents (doc_id, course_id, filename)
        VALUES ('doc-other', 'course-2', 'other-course.txt');
        INSERT INTO course_materials (doc_id, course_id, filename)
        VALUES ('doc-1', 'course-1', 'notes.txt');
        INSERT INTO course_materials (doc_id, course_id, filename)
        VALUES ('doc-2', 'course-1', 'guide.txt');
        """
    )
    conn.commit()
    conn.close()
    ensure_course_structure_tables(path)
    return path


def _doc(
    doc_id,
    course_id="course-1",
    *,
    status="ready",
    governance="approved",
    publication="published",
    category=None,
    session_type="general",
    enabled=True,
    filename=None,
):
    metadata = {"publication_status": publication}
    if category is not None:
        metadata["material_category"] = category
    if session_type:
        metadata["material_session_type"] = session_type
    return {
        "doc_id": doc_id,
        "course_id": course_id,
        "filename": filename or f"{doc_id}.txt",
        "status": status,
        "governance_status": governance,
        "enabled": enabled,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def test_classification_roundtrip_and_mirror(catalog_db):
    updated = set_material_classification(
        catalog_db,
        "teacher-1",
        "course-1",
        "doc-1",
        category="text_material",
        session_type="lecture",
        topic="Business model canvas",
        description="Lecture notes for week 1.",
    )
    assert updated["category"] == "text_material"
    assert updated["category_label"] == "Text material"
    assert updated["session_type"] == "lecture"
    assert updated["topic"] == "Business model canvas"
    assert updated["is_categorized"] is True

    # Read back from both mirrors.
    with sqlite3.connect(catalog_db) as conn:
        document_metadata = json.loads(
            conn.execute(
                "SELECT metadata FROM documents WHERE doc_id = 'doc-1'"
            ).fetchone()[0]
        )
        mirrored = conn.execute(
            "SELECT topic, description, metadata FROM course_materials "
            "WHERE doc_id = 'doc-1'"
        ).fetchone()
    assert document_metadata["material_category"] == "text_material"
    assert mirrored[0] == "Business model canvas"
    assert mirrored[1] == "Lecture notes for week 1."
    assert json.loads(mirrored[2])["material_session_type"] == "lecture"

    # Unknown session types are rejected; empty category clears classification.
    with pytest.raises(ValidationError, match="session type"):
        set_material_classification(
            catalog_db, "teacher-1", "course-1", "doc-1",
            session_type="seminar",
        )
    with pytest.raises(ValidationError, match="category"):
        set_material_classification(
            catalog_db, "teacher-1", "course-1", "doc-1",
            category="exam_paper",
        )
    cleared = set_material_classification(
        catalog_db, "teacher-1", "course-1", "doc-1", category="",
    )
    assert cleared["category"] is None
    assert cleared["is_categorized"] is False


def test_classification_is_owner_scoped(catalog_db):
    # Another teacher may not classify materials of course-1.
    with pytest.raises(AuthorizationError):
        set_material_classification(
            catalog_db, "teacher-2", "course-1", "doc-1",
            category="text_material",
        )
    # The course owner may.
    set_material_classification(
        catalog_db, "teacher-1", "course-1", "doc-1",
        category="recommendations",
    )
    # An administrator may manage any course.
    set_material_classification(
        catalog_db, "admin-1", "course-1", "doc-2",
        category="methodological_guide",
    )
    # A material from another course cannot be claimed.
    with pytest.raises(AuthorizationError, match="does not belong"):
        set_material_classification(
            catalog_db, "teacher-1", "course-1", "doc-other",
            category="text_material",
        )
    # Unknown material raises NotFoundError.
    with pytest.raises(NotFoundError):
        get_material_classification(catalog_db, "missing-doc")


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

def test_inventory_reports_missing_categories_for_empty_course(catalog_db):
    inventory = load_course_inventory(
        catalog_db, "course-1", [], course_title="Course One"
    )
    assert inventory["material_count"] == 0
    assert inventory["missing_categories"] == CATEGORY_ORDER
    assert inventory["available_categories"] == []
    assert inventory["is_complete"] is False
    assert inventory["coverage_ratio"] == 0.0
    assert inventory["required_category_count"] == len(MATERIAL_CATEGORIES)
    assert inventory["covered_required_count"] == 0
    assert all(record["missing"] for record in inventory["categories"])
    assert inventory["publication_gaps"] == []


def test_inventory_counts_categories_states_and_visibility():
    documents = [
        _doc("d-text", category="text_material"),
        _doc(
            "d-guide",
            category="methodological_guide",
            governance="pending_review",
            publication="draft",
            enabled=False,
        ),
        _doc("d-plain", category=None),
        _doc("d-other-course", course_id="other", category="text_material"),
    ]
    inventory = build_material_inventory(
        "course-1", documents, course_title="Course One"
    )
    # Course scoping: the foreign document is excluded entirely.
    assert inventory["material_count"] == 3
    by_key = {record["category"]: record for record in inventory["categories"]}
    assert by_key["text_material"]["total"] == 1
    assert by_key["text_material"]["student_visible"] == 1
    assert by_key["text_material"]["availability"] == "available"
    assert by_key["methodological_guide"]["total"] == 1
    assert by_key["methodological_guide"]["student_visible"] == 0
    assert by_key["recommendations"]["missing"] is True
    assert inventory["missing_categories"] == [
        "recommendations",
        "worked_example",
        "learning_resource",
    ]
    assert inventory["publication_gaps"] == ["methodological_guide"]
    assert inventory["uncategorized_count"] == 1
    assert inventory["uncategorized_materials"][0]["doc_id"] == "d-plain"
    # Visibility never depends on the category: the uncategorised but
    # published material counts as visible too.
    assert inventory["student_visible_count"] == 2
    assert inventory["is_complete"] is False
    # States are derived, not invented.
    guide_states = by_key["methodological_guide"]["states"]
    assert guide_states == {"pending_review": 1}


def test_inventory_rejects_unrecognized_category_without_hiding_it():
    documents = [_doc("d-weird", category="mystery_category")]
    inventory = build_material_inventory("course-1", documents)
    assert inventory["uncategorized_count"] == 0
    assert inventory["unrecognized_categories"] == {"mystery_category": 1}
    assert inventory["missing_categories"] == CATEGORY_ORDER
    # The unknown material is still counted in the total.
    assert inventory["material_count"] == 1


def test_inventory_includes_structure_and_placements(catalog_db):
    unit_id = create_unit(catalog_db, "teacher-1", "course-1", "Module 1")
    lesson_id = save_lesson(
        catalog_db, "teacher-1", "course-1", unit_id, "Topic 1",
    )
    save_material_link(
        catalog_db, "teacher-1", "course-1", "doc-1",
        unit_id=unit_id, lesson_id=lesson_id, display_name="Notes",
    )
    documents = [
        _doc("doc-1", category="text_material"),
        _doc("doc-2", category="worked_example"),
    ]
    inventory = load_course_inventory(
        catalog_db, "course-1", documents, course_title="Course One"
    )
    assert inventory["module_count"] == 1
    assert inventory["topic_count"] == 1
    assert inventory["placed_count"] == 1
    assert inventory["unplaced_count"] == 1
    text_record = next(
        record for record in inventory["categories"]
        if record["category"] == "text_material"
    )
    assert text_record["materials"][0]["placed"] is True
    assert text_record["materials"][0]["unit_id"] == unit_id
    assert text_record["materials"][0]["lesson_id"] == lesson_id


def test_inventory_uses_explicit_published_set_when_provided():
    documents = [
        _doc("d-a", category="text_material"),
        _doc("d-b", category="text_material"),
    ]
    inventory = build_material_inventory(
        "course-1", documents, published_doc_ids={"d-a"}
    )
    record = inventory["categories"][0]
    assert record["student_visible"] == 1
    assert inventory["student_visible_count"] == 1


# ---------------------------------------------------------------------------
# Student-visibility helper (mirrors CourseMaterialService rules)
# ---------------------------------------------------------------------------

def test_is_student_visible_follows_governance_and_publication_rules():
    assert is_student_visible(_doc("d")) is True
    assert is_student_visible(_doc("d", status="processing")) is False
    assert is_student_visible(
        _doc("d", status="processing_error")
    ) is False
    assert is_student_visible(
        _doc("d", governance="pending_review", publication="draft",
             enabled=False)
    ) is False
    assert is_student_visible(
        _doc("d", governance="rejected", enabled=False)
    ) is False
    assert is_student_visible(
        _doc("d", publication="unpublished", enabled=False)
    ) is False
    # Legacy record without any publication flag stays visible.
    legacy = _doc("d")
    del legacy["metadata"]["publication_status"]
    assert is_student_visible(legacy) is True
    # Category never affects visibility.
    categorized = _doc("d", category="text_material")
    assert is_student_visible(categorized) is True


def test_category_labels_are_stable():
    assert category_label(None) == "Uncategorised"
    assert category_label("text_material") == "Text material"
    assert category_label("unknown") == "unknown"


# ---------------------------------------------------------------------------
# Integration with CourseMaterialService
# ---------------------------------------------------------------------------

def test_classification_survives_replacement_and_inventory_counts(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    _ensure_actor(store)

    imported = service.import_document(
        "original.txt", b"first version", "course-a"
    )
    doc_id = imported["document"]["doc_id"]

    # ensure_course creates the course without an owner, so use an
    # administrator actor for the classification write.
    set_material_classification(
        str(store.meta_db_path),
        "admin-1",
        "course-a",
        doc_id,
        category="text_material",
        session_type="lecture",
        topic="Week 1",
    )

    # The course must exist with an owner for authorisation: ensure_course
    # creates it without owner_user_id, so make the actor an administrator.
    replaced = service.replace_material(
        doc_id, "course-a", "replacement.txt", b"second version"
    )
    new_doc_id = replaced["document"]["doc_id"]

    carried = get_material_classification(str(store.meta_db_path), new_doc_id)
    assert carried["category"] == "text_material"
    assert carried["session_type"] == "lecture"
    assert carried["topic"] == "Week 1"

    inventory = service.course_material_inventory(
        "course-a", course_title="Course A"
    )
    assert inventory["material_count"] == 2  # archived original + replacement
    text_record = next(
        record for record in inventory["categories"]
        if record["category"] == "text_material"
    )
    assert text_record["total"] == 2
    assert inventory["uncategorized_count"] == 0
    # Only the replacement is publishable/visible; original is archived.
    assert inventory["student_visible_count"] == 0  # neither published yet

    service.approve(new_doc_id)
    service.publish(new_doc_id)
    inventory = service.course_material_inventory(
        "course-a", course_title="Course A"
    )
    assert inventory["student_visible_count"] == 1
    assert inventory["publication_gaps"] == []

    store._db.close()


def test_inventory_never_marks_missing_category_as_complete(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    _ensure_actor(store)
    imported = service.import_document("notes.txt", b"content", "course-a")
    doc_id = imported["document"]["doc_id"]
    set_material_classification(
        str(store.meta_db_path), "admin-1", "course-a", doc_id,
        category="text_material",
    )
    service.approve(doc_id)
    service.publish(doc_id)

    inventory = service.course_material_inventory("course-a")
    assert inventory["is_complete"] is False
    assert "methodological_guide" in inventory["missing_categories"]
    assert "recommendations" in inventory["missing_categories"]
    assert "worked_example" in inventory["missing_categories"]
    assert "learning_resource" in inventory["missing_categories"]
    assert inventory["coverage_ratio"] < 1.0
    store._db.close()
