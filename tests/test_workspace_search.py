"""Tests for the global workspace search in the top bar."""

from ui.layout import _workspace_results


def test_workspace_search_finds_pages_courses_materials_and_people(
    tmp_path, monkeypatch
):
    from src.vector_database.faiss_vector_db import FAISSVectorStore

    db_path = tmp_path / "local_memory.db"
    store = FAISSVectorStore(
        index_path=tmp_path / "faiss_index.bin",
        meta_db_path=db_path,
        embedding_dim=384,
    )
    store.ensure_course("course-1", "Linear Algebra")
    store.register_document(
        filename="lecture_02.m4v",
        file_hash="hash-search",
        file_size=100,
        source_type="video",
        total_pages=0,
        course_id="course-1",
        governance_status="pending_review",
        metadata={},
        status="ready",
        enabled=False,
    )
    monkeypatch.setattr("src.core.config.vector_metadata_db", lambda: str(db_path))
    monkeypatch.setattr(
        "src.security.user_manager.list_users",
        lambda db_path, include_inactive=True: [
            {"id": "u1", "display_name": "Prof Saif", "username": "saif", "role": "teacher"}
        ],
    )
    items = [{"label": "Course Management", "page": "course_management"}]

    pages = _workspace_results("course", "teacher", items)
    assert any(result["kind"] == "Page" for result in pages)
    assert any(result["kind"] == "Course" for result in pages)

    materials = _workspace_results("lecture_02", "teacher", items)
    assert any(result["label"] == "lecture_02.m4v" for result in materials)
    assert materials[0]["course_id"] == "course-1"

    people = _workspace_results("saif", "teacher", items)
    assert any(result["kind"] == "Person" for result in people)

    assert _workspace_results("saif", "student", items) == []
