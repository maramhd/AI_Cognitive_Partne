import sqlite3

import pytest

from src.courses.course_ai_prompt_service import (
    ensure_course_ai_prompt_tables,
    get_active_course_ai_prompt,
    list_course_ai_prompts,
    set_course_ai_prompt,
)


@pytest.fixture()
def db_path(tmp_path):
    path = str(tmp_path / "prompt-scopes.db")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE courses (course_id TEXT PRIMARY KEY);
        INSERT INTO courses VALUES ('course-a');
        CREATE TABLE course_units (
            unit_id TEXT PRIMARY KEY,
            course_id TEXT NOT NULL,
            title TEXT NOT NULL
        );
        INSERT INTO course_units VALUES ('unit-a', 'course-a', 'Unit A');
        CREATE TABLE course_lessons (
            lesson_id TEXT PRIMARY KEY,
            course_id TEXT NOT NULL,
            unit_id TEXT NOT NULL,
            title TEXT NOT NULL
        );
        INSERT INTO course_lessons VALUES
            ('lesson-a', 'course-a', 'unit-a', 'Lesson A');
        CREATE TABLE assignments (
            assignment_id TEXT PRIMARY KEY,
            course_id TEXT NOT NULL,
            title TEXT NOT NULL
        );
        INSERT INTO assignments VALUES
            ('task-a', 'course-a', 'Task A');
        """
    )
    conn.commit()
    conn.close()
    ensure_course_ai_prompt_tables(path)
    return path


def _set(db_path, title, *, unit_id=None, lesson_id=None, task_id=None):
    return set_course_ai_prompt(
        db_path=db_path,
        course_id="course-a",
        created_by="teacher-a",
        title=title,
        system_prompt=f"Guidance for {title}",
        unit_id=unit_id,
        lesson_id=lesson_id,
        task_id=task_id,
    )


def test_prompt_context_falls_back_task_lesson_unit_course(db_path):
    _set(db_path, "course")
    _set(db_path, "unit", unit_id="unit-a")
    _set(db_path, "lesson", lesson_id="lesson-a")
    _set(db_path, "task", task_id="task-a")

    assert get_active_course_ai_prompt(
        db_path, "course-a", lesson_id="lesson-a", unit_id="unit-a", task_id="task-a"
    )["title"] == "task"
    assert get_active_course_ai_prompt(
        db_path, "course-a", lesson_id="lesson-a", unit_id="unit-a"
    )["title"] == "lesson"

    prompts = list_course_ai_prompts(db_path, "course-a", include_inactive=True)
    by_title = {prompt["title"]: prompt for prompt in prompts}
    from src.courses.course_ai_prompt_service import deactivate_course_ai_prompt

    deactivate_course_ai_prompt(db_path, by_title["lesson"]["prompt_id"])
    assert get_active_course_ai_prompt(
        db_path, "course-a", lesson_id="lesson-a"
    )["title"] == "unit"

    deactivate_course_ai_prompt(db_path, by_title["unit"]["prompt_id"])
    assert get_active_course_ai_prompt(
        db_path, "course-a", lesson_id="lesson-a"
    )["title"] == "course"


def test_new_active_version_only_replaces_same_scope(db_path):
    _set(db_path, "course-v1")
    _set(db_path, "unit-v1", unit_id="unit-a")
    _set(db_path, "unit-v2", unit_id="unit-a")

    active = list_course_ai_prompts(db_path, "course-a")
    assert {prompt["title"] for prompt in active} == {"course-v1", "unit-v2"}
    assert get_active_course_ai_prompt(db_path, "course-a")["title"] == "course-v1"
    assert get_active_course_ai_prompt(
        db_path, "course-a", unit_id="unit-a"
    )["title"] == "unit-v2"


@pytest.mark.parametrize(
    "scope",
    [
        {"unit_id": "missing-unit"},
        {"lesson_id": "missing-lesson"},
        {"task_id": "missing-task"},
    ],
)
def test_prompt_scope_must_belong_to_course(db_path, scope):
    with pytest.raises(ValueError, match="does not belong to this course"):
        _set(db_path, "invalid", **scope)


def test_prompt_cannot_mix_scope_types(db_path):
    with pytest.raises(ValueError, match="only one scope"):
        _set(db_path, "invalid", unit_id="unit-a", lesson_id="lesson-a")


def test_legacy_prompt_schema_gets_additive_scope_columns(tmp_path):
    path = str(tmp_path / "legacy-prompts.db")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE course_ai_prompts (
            prompt_id TEXT PRIMARY KEY,
            course_id TEXT NOT NULL,
            lesson_id TEXT,
            title TEXT NOT NULL,
            system_prompt TEXT NOT NULL,
            is_active INTEGER NOT NULL,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO course_ai_prompts VALUES
            ('prompt-old', 'course-a', NULL, 'Old', 'Old guidance', 1,
             'teacher-a', '2026-01-01', '2026-01-01');
        """
    )
    conn.commit()
    conn.close()

    ensure_course_ai_prompt_tables(path)

    prompt = get_active_course_ai_prompt(path, "course-a")
    assert prompt["prompt_id"] == "prompt-old"
    assert prompt["unit_id"] is None
    assert prompt["task_id"] is None
