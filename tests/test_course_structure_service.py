import sqlite3

import pytest

from src.core.exceptions import AuthorizationError, ValidationError
from src.courses.course_structure_service import (
    create_unit,
    delete_lesson,
    delete_unit,
    ensure_course_structure_tables,
    list_course_structure,
    list_material_links,
    remove_material_link,
    reorder_lessons,
    reorder_units,
    save_lesson,
    save_material_link,
    update_unit,
)


@pytest.fixture()
def structure_db(tmp_path):
    path = str(tmp_path / "course-structure.db")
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
            doc_id TEXT PRIMARY KEY, course_id TEXT NOT NULL
        );
        CREATE TABLE course_concepts (
            concept_id TEXT PRIMARY KEY, course_id TEXT NOT NULL
        );
        INSERT INTO users VALUES ('teacher-1', 'teacher', 'active');
        INSERT INTO users VALUES ('teacher-2', 'teacher', 'active');
        INSERT INTO users VALUES ('admin-1', 'administrator', 'active');
        INSERT INTO courses VALUES ('course-1', 'teacher-1', 'Course');
        INSERT INTO documents VALUES ('doc-1', 'course-1');
        INSERT INTO course_concepts VALUES ('concept-1', 'course-1');
        """
    )
    conn.commit()
    conn.close()
    ensure_course_structure_tables(path)
    return path


def test_units_lessons_order_and_material_links_persist(structure_db):
    first = create_unit(structure_db, "teacher-1", "course-1", "Unit 1")
    second = create_unit(structure_db, "teacher-1", "course-1", "Unit 2")
    lesson_a = save_lesson(
        structure_db, "teacher-1", "course-1", first, "Lesson A",
    )
    lesson_b = save_lesson(
        structure_db, "teacher-1", "course-1", first, "Lesson B",
    )
    update_unit(structure_db, "teacher-1", "course-1", second, "Updated Unit")
    save_lesson(
        structure_db, "teacher-1", "course-1", first, "Updated Lesson A",
        lesson_id=lesson_a,
    )

    reorder_units(structure_db, "teacher-1", "course-1", [second, first])
    reorder_lessons(
        structure_db, "teacher-1", "course-1", first, [lesson_b, lesson_a],
    )
    save_material_link(
        structure_db, "teacher-1", "course-1", "doc-1",
        unit_id=first, lesson_id=lesson_a, concept_id="concept-1",
        display_name="Lecture notes",
    )

    saved = list_course_structure(structure_db, "teacher-1", "course-1")
    assert [unit["unit_id"] for unit in saved] == [second, first]
    assert [lesson["lesson_id"] for lesson in saved[1]["lessons"]] == [
        lesson_b, lesson_a,
    ]
    assert saved[1]["lessons"][1]["title"] == "Updated Lesson A"
    link = list_material_links(structure_db, "teacher-1", "course-1")["doc-1"]
    assert link["lesson_id"] == lesson_a
    assert link["concept_id"] == "concept-1"
    assert link["display_name"] == "Lecture notes"

    with pytest.raises(ValidationError, match="placements"):
        delete_lesson(structure_db, "teacher-1", "course-1", lesson_a)
    with pytest.raises(ValidationError, match="exactly once"):
        reorder_units(structure_db, "teacher-1", "course-1", [first])

    assert remove_material_link(
        structure_db, "teacher-1", "course-1", "doc-1",
    )
    delete_lesson(structure_db, "teacher-1", "course-1", lesson_a)
    delete_lesson(structure_db, "teacher-1", "course-1", lesson_b)
    delete_unit(structure_db, "teacher-1", "course-1", first)


def test_course_structure_is_owner_scoped(structure_db):
    with pytest.raises(AuthorizationError):
        create_unit(structure_db, "teacher-2", "course-1", "Unauthorized")
    with pytest.raises(AuthorizationError):
        list_material_links(structure_db, "teacher-2", "course-1")
