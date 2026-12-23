import sqlite3

from src.generation.rag import RAGGenerator
from src.assignments.assignment_service import AssignmentService
from src.courses.course_material_service import CourseMaterialService
from src.security.admin_service import AdminService
from src.security.user_manager import (
    bootstrap_administrator,
    create_user,
    has_course_access,
)
from src.vector_database.faiss_vector_db import FAISSVectorStore
from ui.pages.student_dashboard import _student_courses


def _database(tmp_path):
    db_path = tmp_path / "admin_access.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """CREATE TABLE users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            display_name TEXT,
            role TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE course_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            course_id TEXT NOT NULL,
            enrolled_at TEXT NOT NULL,
            UNIQUE(user_id, course_id)
        )"""
    )
    conn.commit()
    conn.close()
    return str(db_path)


def test_admin_course_enrollment_is_persistent_and_unique(tmp_path):
    db_path = _database(tmp_path)
    admin_id = bootstrap_administrator(
        db_path, "admin", "SecurePass123!", "Administrator"
    )
    student_id = create_user(
        db_path, "student", "SecurePass123!", "student", "Student"
    )
    other_student_id = create_user(
        db_path, "other", "SecurePass123!", "student", "Other Student"
    )
    store = FAISSVectorStore(
        index_path=str(tmp_path / "faiss.bin"),
        meta_db_path=db_path,
        embedding_dim=8,
    )
    service = AdminService(db_path)
    course_id = service.create_course(admin_id, "Course", "Description")

    assert not has_course_access(db_path, student_id, course_id)
    service.update_course(
        admin_id, course_id, "Course", "Description", None, "published"
    )
    assert service.enroll_student(admin_id, student_id, course_id)
    assert not service.enroll_student(admin_id, student_id, course_id)
    assert has_course_access(db_path, student_id, course_id)
    assert not has_course_access(db_path, other_student_id, course_id)
    assert [course["course_id"] for course in store.list_courses_for_student(student_id)] == [
        course_id
    ]
    assert store.list_courses_for_student(other_student_id) == []

    assert service.remove_student(admin_id, student_id, course_id)
    assert not has_course_access(db_path, student_id, course_id)
    activity = service.list_recent_activity()
    assert [item["action"] for item in activity][:3] == [
        "enrollment.removed",
        "enrollment.added",
        "course.updated",
    ]
    store._db.close()


def test_restored_enrolled_course_appears_in_student_course_lists(tmp_path):
    db_path = _database(tmp_path)
    admin_id = bootstrap_administrator(
        db_path, "admin", "SecurePass123!", "Administrator"
    )
    student_id = create_user(
        db_path, "student", "SecurePass123!", "student", "Student"
    )
    store = FAISSVectorStore(
        index_path=str(tmp_path / "faiss.bin"),
        meta_db_path=db_path,
        embedding_dim=8,
    )
    service = AdminService(db_path)
    course_id = service.create_course(admin_id, "Business Analysis Tools", "Test")
    service.enroll_student(admin_id, student_id, course_id)
    service.update_course(
        admin_id, course_id, "Business Analysis Tools", "Test", None, "archived"
    )

    assert store.list_courses_for_student(student_id) == []
    assert _student_courses(db_path, student_id) == []

    service.update_course(
        admin_id, course_id, "Business Analysis Tools", "Test", None, "active"
    )

    assert [course["course_id"] for course in store.list_courses_for_student(student_id)] == [
        course_id
    ]
    assert [course["course_id"] for course in _student_courses(db_path, student_id)] == [
        course_id
    ]
    store._db.close()


def test_rag_rejects_student_outside_enrollment_before_retrieval(tmp_path):
    db_path = _database(tmp_path)
    create_user(db_path, "student", "SecurePass123!", "student", "Student")

    class NoRetrievalEmbeddings:
        def generate_query_embedding(self, query):
            raise AssertionError("Unauthorized query reached embedding retrieval")

    class NoRetrievalVectorStore:
        meta_db_path = db_path

    rag = RAGGenerator(
        embedding_generator=NoRetrievalEmbeddings(),
        vector_db=NoRetrievalVectorStore(),
    )
    result = rag.generate_response(
        "Tell me about another course",
        course_id="not-enrolled",
        student_id="student-id-not-in-database",
    )

    assert result.error == "Student is not enrolled in the requested course."
    assert result.sources_used == []
    assert result.backend == "course-access-check"


def test_rag_refuses_questions_not_grounded_in_course_materials(tmp_path):
    db_path = _database(tmp_path)
    admin_id = bootstrap_administrator(
        db_path, "admin", "SecurePass123!", "Administrator"
    )
    student_id = create_user(
        db_path, "student", "SecurePass123!", "student", "Student"
    )
    store = FAISSVectorStore(
        index_path=str(tmp_path / "faiss.bin"),
        meta_db_path=db_path,
        embedding_dim=8,
    )
    service = AdminService(db_path)
    course_id = service.create_course(admin_id, "Course", "Description")
    service.update_course(
        admin_id, course_id, "Course", "Description", None, "published"
    )
    service.enroll_student(admin_id, student_id, course_id)

    class TestEmbeddings:
        def get_model_name(self):
            return "test"

        def generate_query_embedding(self, query):
            return [0.0] * 8

    class CourseOnlyStore:
        meta_db_path = db_path

        def get_embedding_models(self, course_id=None):
            assert course_id == self.course_id
            return []

        def search(self, **kwargs):
            assert kwargs["course_id"] == self.course_id
            return [
                {
                    "id": "chunk-1",
                    "content": "The course covers value propositions and business models.",
                    "citation": {"source_file": "course.pdf", "source_type": "pdf"},
                    "metadata": {},
                }
            ]

        def __init__(self):
            self.course_id = course_id

    class NoAnswerModel:
        def generate_with_system(self, **kwargs):
            raise AssertionError("Out-of-scope question reached the language model")

    rag = RAGGenerator(
        embedding_generator=TestEmbeddings(),
        vector_db=CourseOnlyStore(),
        llm=NoAnswerModel(),
    )
    result = rag.generate_response(
        "What is the weather on Mars?",
        course_id=course_id,
        student_id=student_id,
    )

    assert result.backend == "grounding-check"
    assert result.error is None
    assert result.retrieval_count == 1
    assert "not contain enough information" in result.response
    store._db.close()


def test_assignment_status_and_safe_deletion(tmp_path):
    db_path = tmp_path / "assignments.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE assignments (
            assignment_id TEXT PRIMARY KEY, course_id TEXT NOT NULL,
            title TEXT NOT NULL, description TEXT, requirements TEXT,
            deadline TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE student_submissions (
            submission_id TEXT PRIMARY KEY, assignment_id TEXT NOT NULL
        );
        CREATE TABLE assessment_rubrics (
            rubric_id TEXT PRIMARY KEY, assignment_id TEXT NOT NULL
        );
        CREATE TABLE assignment_attachments (
            attachment_id TEXT PRIMARY KEY, assignment_id TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()
    service = AssignmentService(str(db_path), str(tmp_path / "data"))

    assignment_id = service.create_assignment(
        "course-a", "Draft", "Description", "Requirements", status="draft"
    )
    assert service.get_assignment(assignment_id)["status"] == "draft"
    service.update_assignment(assignment_id, status="published")
    assert service.get_assignment(assignment_id)["status"] == "published"
    service.delete_assignment(assignment_id)
    assert service.get_assignment(assignment_id) is None

    dependent_id = service.create_assignment(
        "course-a", "Submitted", "Description", "Requirements"
    )
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO student_submissions VALUES (?, ?)",
        ("submission-1", dependent_id),
    )
    conn.commit()
    conn.close()
    try:
        service.delete_assignment(dependent_id)
    except ValueError as error:
        assert "submissions" in str(error)
    else:
        raise AssertionError("Assignments with submissions must not be deleted")


def test_material_deletion_removes_stored_file_and_rejects_wrong_course(tmp_path):
    stored_file = tmp_path / "course_materials" / "course-key" / "doc-id" / "lesson.pdf"
    stored_file.parent.mkdir(parents=True)
    stored_file.write_bytes(b"%PDF-1.4 test")

    class Store:
        def __init__(self):
            self.deleted = []
            self.meta_db_path = tmp_path / "metadata.db"

        def list_documents(self):
            return [
                {
                    "doc_id": "doc-id",
                    "course_id": "course-a",
                    "filename": "lesson.pdf",
                    "metadata": {
                        "stored_file": "course_materials/course-key/doc-id/lesson.pdf"
                    },
                }
            ]

        def list_images(self, course_id):
            return []

        def delete_document(self, doc_id):
            self.deleted.append(doc_id)
            return 3

    store = Store()
    service = CourseMaterialService(
        vector_store=store,
        embedding_generator=None,
        data_dir=str(tmp_path),
    )
    try:
        service.delete_material("doc-id", "course-b")
    except PermissionError:
        pass
    else:
        raise AssertionError("Cross-course material deletion must be rejected")
    assert stored_file.exists()
    assert not store.deleted

    assert service.delete_material("doc-id", "course-a") == 3
    assert not stored_file.exists()
    assert store.deleted == ["doc-id"]
