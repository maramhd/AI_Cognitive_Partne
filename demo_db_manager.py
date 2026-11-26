"""
Demo database manager for the AI Cognitive Partner Platform.

Creates and manages an isolated demo environment with separate database
and vector index files under data/demo/. Production data under data/
is never touched.

Demo credentials:
  Teacher:    demo_teacher / TeacherDemo2026!
  Student A:  demo_student1 / StudentDemo2026!
  Student B:  demo_student2 / StudentDemo2026!

All initialization is idempotent - running repeatedly does not create
duplicate users, courses, enrollments, or assignments.
"""

import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.security.user_manager import _hash as hash_password, _conn as db_conn
from src.security.security import validate_upload, sanitize_filename

# ---------------------------------------------------------------------------
# Paths (isolated demo environment under data/demo/)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_DATA_DIR = Path(
    os.getenv("ACP_DEMO_DATA_DIR", str(_PROJECT_ROOT / "data" / "demo"))
).resolve()
DEMO_DB_PATH = DEMO_DATA_DIR / "local_memory_demo.db"
DEMO_FAISS_PATH = DEMO_DATA_DIR / "faiss_index_demo.bin"

# Ensure demo directory exists
DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Demo credentials
# ---------------------------------------------------------------------------
DEMO_ADMIN = {
    "username": "demo_admin",
    "password": "AdminDemo2026!",
    "role": "administrator",
    "display_name": "System Administrator",
}

DEMO_TEACHER = {
    "username": "demo_teacher",
    "password": "TeacherDemo2026!",
    "role": "teacher",
    "display_name": "Dr. Elena Vance",
}

DEMO_STUDENTS = [
    {
        "username": "demo_student1",
        "password": "StudentDemo2026!",
        "role": "student",
        "display_name": "Marcus Sterling",
    },
    {
        "username": "demo_student2",
        "password": "StudentDemo2026!",
        "role": "student",
        "display_name": "Sofia Chen",
    },
    {
        "username": "demo_student3",
        "password": "demo_student3",
        "role": "student",
        "display_name": "Demo Student 3",
    },
]

# ---------------------------------------------------------------------------
# Demo course
# ---------------------------------------------------------------------------
DEMO_COURSE_ID = "demo_course_entrepreneurship"
DEMO_COURSE_TITLE = "Practical Entrepreneurship"
DEMO_COURSE_DESCRIPTION = (
    "A comprehensive introduction to entrepreneurship covering market analysis, "
    "business models, customer segmentation, value propositions, and business planning. "
    "Students will develop and validate a complete business model canvas through "
    "hands-on assignments and peer feedback."
)

# ---------------------------------------------------------------------------
# Demo educational materials
# ---------------------------------------------------------------------------
DEMO_MATERIALS = [
    {
        "filename": "Introduction to Entrepreneurship.pdf",
        "description": "Foundational concepts of entrepreneurship, the entrepreneurial mindset, and the startup lifecycle.",
        "topic": "Module 1: Introduction",
        "source_path": str(_PROJECT_ROOT / "sourses" / "УМК-en.pdf"),
    },
    {
        "filename": "Market Analysis Framework.pdf",
        "description": "Frameworks for analyzing markets, including TAM/SAM/SOM, competitive positioning, and market sizing.",
        "topic": "Module 2: Market Analysis",
        "source_path": str(_PROJECT_ROOT / "sourses" / "Лекция 2.pdf"),
    },
    {
        "filename": "Business Models.pdf",
        "description": "Business model canvas, revenue models, cost structures, and value proposition design.",
        "topic": "Module 3: Business Models",
        "source_path": str(_PROJECT_ROOT / "sourses" / "УМК-en.pdf"),
    },
    {
        "filename": "Customer Segmentation.pdf",
        "description": "Techniques for identifying and segmenting customer groups, personas, and early adopters.",
        "topic": "Module 4: Customer Segmentation",
        "source_path": str(_PROJECT_ROOT / "sourses" / "Лекция 2.pdf"),
    },
    {
        "filename": "Value Proposition.pdf",
        "description": "Crafting compelling value propositions that address customer pains and gains.",
        "topic": "Module 5: Value Proposition",
        "source_path": str(_PROJECT_ROOT / "sourses" / "УМК-en.pdf"),
    },
    {
        "filename": "Business Planning.pdf",
        "description": "Developing a complete business plan including financial projections, operations, and go-to-market strategy.",
        "topic": "Module 6: Business Planning",
        "source_path": str(_PROJECT_ROOT / "sourses" / "Лекция 2.pdf"),
    },
]

# ---------------------------------------------------------------------------
# Demo assignments
# ---------------------------------------------------------------------------
DEMO_ASSIGNMENTS = [
    {
        "title": "Market Analysis",
        "description": "Conduct a market analysis for a new venture idea. Include TAM/SAM/SOM sizing, competitive landscape, and target customer segments.",
        "requirements": "Submit a 3-5 page PDF document with your market analysis. Cite at least 3 sources from the course materials.",
        "deadline": "2026-12-15T23:59:00",
    },
    {
        "title": "Business Model Development",
        "description": "Develop a complete Business Model Canvas for your venture. Include all 9 building blocks with justifications.",
        "requirements": "Submit a PDF document with your Business Model Canvas and a brief narrative explaining each block.",
        "deadline": "2026-12-22T23:59:00",
    },
]

# ---------------------------------------------------------------------------
# Database initialization
# ---------------------------------------------------------------------------

def _init_demo_schema(conn: sqlite3.Connection) -> None:
    """Create all demo tables if they don't exist. Idempotent."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            display_name TEXT,
            role TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS roles (
            id TEXT PRIMARY KEY,
            name TEXT UNIQUE NOT NULL,
            description TEXT
        );

        CREATE TABLE IF NOT EXISTS courses (
            course_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT,
            owner_user_id TEXT,
            institution_id TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL,
            metadata TEXT
        );

        CREATE TABLE IF NOT EXISTS course_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            course_id TEXT NOT NULL,
            enrolled_at TEXT NOT NULL,
            UNIQUE(user_id, course_id)
        );

        CREATE TABLE IF NOT EXISTS course_materials (
            doc_id TEXT PRIMARY KEY,
            course_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            file_size INTEGER,
            source_type TEXT,
            total_pages INTEGER,
            uploaded_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'processing',
            governance_status TEXT NOT NULL DEFAULT 'pending_review',
            publication_status TEXT NOT NULL DEFAULT 'draft',
            topic TEXT,
            description TEXT,
            metadata TEXT,
            FOREIGN KEY (course_id) REFERENCES courses(course_id)
        );

        CREATE TABLE IF NOT EXISTS material_versions (
            version_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            version_number INTEGER NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            changelog TEXT,
            FOREIGN KEY (doc_id) REFERENCES course_materials(doc_id)
        );

        CREATE TABLE IF NOT EXISTS assignments (
            assignment_id TEXT PRIMARY KEY,
            course_id TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            requirements TEXT,
            deadline TEXT,
            status TEXT NOT NULL DEFAULT 'draft',
            created_at TEXT NOT NULL,
            FOREIGN KEY (course_id) REFERENCES courses(course_id)
        );

        CREATE TABLE IF NOT EXISTS assignment_attachments (
            attachment_id TEXT PRIMARY KEY,
            assignment_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            attached_at TEXT NOT NULL,
            FOREIGN KEY (assignment_id) REFERENCES assignments(assignment_id)
        );

        CREATE TABLE IF NOT EXISTS student_submissions (
            submission_id TEXT PRIMARY KEY,
            assignment_id TEXT NOT NULL,
            student_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            file_size INTEGER,
            submitted_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'draft',
            metadata TEXT,
            FOREIGN KEY (assignment_id) REFERENCES assignments(assignment_id)
        );

        CREATE TABLE IF NOT EXISTS submission_files (
            file_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            FOREIGN KEY (submission_id) REFERENCES student_submissions(submission_id)
        );

        CREATE TABLE IF NOT EXISTS assessment_rubrics (
            rubric_id TEXT PRIMARY KEY,
            assignment_id TEXT NOT NULL,
            criterion TEXT NOT NULL,
            max_score INTEGER NOT NULL,
            description TEXT,
            FOREIGN KEY (assignment_id) REFERENCES assignments(assignment_id)
        );

        CREATE TABLE IF NOT EXISTS ai_preliminary_assessments (
            assessment_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL,
            ai_summary TEXT,
            ai_strengths TEXT,
            ai_weaknesses TEXT,
            ai_requirements_comparison TEXT,
            ai_improvements TEXT,
            ai_rubric_observations TEXT,
            ai_preliminary_score INTEGER,
            created_at TEXT NOT NULL,
            FOREIGN KEY (submission_id) REFERENCES student_submissions(submission_id)
        );

        CREATE TABLE IF NOT EXISTS instructor_final_grades (
            grade_id TEXT PRIMARY KEY,
            submission_id TEXT NOT NULL,
            instructor_id TEXT NOT NULL,
            final_score INTEGER,
            final_letter_grade TEXT,
            written_feedback TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            reviewed_at TEXT,
            FOREIGN KEY (submission_id) REFERENCES student_submissions(submission_id)
        );

        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            course_id TEXT NOT NULL,
            title TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            selected_source_ids TEXT,
            FOREIGN KEY (course_id) REFERENCES courses(course_id)
        );

        CREATE TABLE IF NOT EXISTS conversation_messages (
            message_id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            sources_used TEXT,
            metadata TEXT,
            FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
        );

        CREATE TABLE IF NOT EXISTS selected_conversation_sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            added_at TEXT NOT NULL,
            FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
        );

        CREATE TABLE IF NOT EXISTS student_learning_activity (
            activity_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            course_id TEXT NOT NULL,
            activity_type TEXT NOT NULL,
            activity_data TEXT,
            recorded_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_enrollments_user ON course_enrollments(user_id);
        CREATE INDEX IF NOT EXISTS idx_enrollments_course ON course_enrollments(course_id);
        CREATE INDEX IF NOT EXISTS idx_materials_course ON course_materials(course_id);
        CREATE INDEX IF NOT EXISTS idx_materials_governance ON course_materials(governance_status);
        CREATE INDEX IF NOT EXISTS idx_materials_publication ON course_materials(publication_status);
        CREATE INDEX IF NOT EXISTS idx_assignments_course ON assignments(course_id);
        CREATE INDEX IF NOT EXISTS idx_submissions_assignment ON student_submissions(assignment_id);
        CREATE INDEX IF NOT EXISTS idx_submissions_student ON student_submissions(student_id);
        CREATE INDEX IF NOT EXISTS idx_conversations_student ON conversations(student_id);
        CREATE INDEX IF NOT EXISTS idx_conversations_course ON conversations(course_id);
        CREATE INDEX IF NOT EXISTS idx_messages_conversation ON conversation_messages(conversation_id);
    """)
    conn.commit()


def get_demo_connection() -> sqlite3.Connection:
    """Get a connection to the demo database."""
    conn = sqlite3.connect(str(DEMO_DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    _init_demo_schema(conn)
    return conn


def is_demo_initialized() -> bool:
    """Check if demo data already exists."""
    if not DEMO_DB_PATH.exists():
        return False
    conn = get_demo_connection()
    try:
        count = conn.execute("SELECT COUNT(*) as c FROM users WHERE username = ?",
                             (DEMO_TEACHER["username"],)).fetchone()
        return count["c"] > 0
    finally:
        conn.close()


def create_demo_user(conn: sqlite3.Connection, username: str, password: str,
                     role: str, display_name: str) -> str:
    """Create a demo user if not already exists. Returns user id."""
    existing = conn.execute("SELECT id FROM users WHERE username = ?",
                            (username,)).fetchone()
    if existing:
        return existing["id"]

    uid = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (uid, username, hash_password(password), display_name, role, "active",
         datetime.now().isoformat())
    )
    conn.commit()
    return uid


def initialize_demo_data() -> Dict[str, Any]:
    """
    Initialize the complete demo environment. Idempotent.

    Creates:
    - Demo database with all required tables
    - Demo teacher, students, course, enrollments
    - Demo materials, assignments
    - Copies demo FAISS index (empty initially)

    Returns a summary dict.
    """
    result = {
        "users_created": [],
        "courses_created": [],
        "materials_imported": [],
        "assignments_created": [],
        "status": "success",
        "errors": [],
    }

    try:
        conn = get_demo_connection()

        # Create demo users
        admin_id = create_demo_user(
            conn,
            DEMO_ADMIN["username"],
            DEMO_ADMIN["password"],
            DEMO_ADMIN["role"],
            DEMO_ADMIN["display_name"],
        )
        result["users_created"].append(DEMO_ADMIN["username"])

        teacher_id = create_demo_user(
            conn,
            DEMO_TEACHER["username"],
            DEMO_TEACHER["password"],
            DEMO_TEACHER["role"],
            DEMO_TEACHER["display_name"],
        )
        result["users_created"].append(DEMO_TEACHER["username"])

        student_ids = {}
        for student in DEMO_STUDENTS:
            sid = create_demo_user(
                conn,
                student["username"],
                student["password"],
                student["role"],
                student["display_name"],
            )
            student_ids[student["username"]] = sid
            result["users_created"].append(student["username"])

        # Create demo course
        existing_course = conn.execute(
            "SELECT course_id FROM courses WHERE course_id = ?",
            (DEMO_COURSE_ID,)
        ).fetchone()
        if not existing_course:
            conn.execute(
                "INSERT INTO courses (course_id, title, description, owner_user_id, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (DEMO_COURSE_ID, DEMO_COURSE_TITLE, DEMO_COURSE_DESCRIPTION,
                 teacher_id, "active", datetime.now().isoformat())
            )
            result["courses_created"].append(DEMO_COURSE_TITLE)

        # Enroll students in the course
        for student_username, sid in student_ids.items():
            existing_enrollment = conn.execute(
                "SELECT id FROM course_enrollments WHERE user_id = ? AND course_id = ?",
                (sid, DEMO_COURSE_ID)
            ).fetchone()
            if not existing_enrollment:
                conn.execute(
                    "INSERT INTO course_enrollments (user_id, course_id, enrolled_at) "
                    "VALUES (?, ?, ?)",
                    (sid, DEMO_COURSE_ID, datetime.now().isoformat())
                )

        # Create demo assignments
        for assignment in DEMO_ASSIGNMENTS:
            aid = str(uuid.uuid4())
            existing = conn.execute(
                "SELECT assignment_id FROM assignments WHERE title = ? AND course_id = ?",
                (assignment["title"], DEMO_COURSE_ID)
            ).fetchone()
            if not existing:
                conn.execute(
                    "INSERT INTO assignments (assignment_id, course_id, title, description, "
                    "requirements, deadline, status, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (aid, DEMO_COURSE_ID, assignment["title"], assignment["description"],
                     assignment["requirements"], assignment["deadline"], "published",
                     datetime.now().isoformat())
                )
                result["assignments_created"].append(assignment["title"])

        conn.commit()
        conn.close()

        # Initialize empty demo FAISS index if not exists
        if not DEMO_FAISS_PATH.exists():
            # Copy production index as a starting template, or create empty
            prod_index = _PROJECT_ROOT / "data" / "faiss_index.bin"
            if prod_index.exists():
                shutil.copy2(str(prod_index), str(DEMO_FAISS_PATH))
            else:
                # Create empty FAISS index
                import faiss
                index = faiss.IndexFlatIP(384)
                index = faiss.IndexIDMap2(index)
                faiss.write_index(index, str(DEMO_FAISS_PATH))

        result["status"] = "success"
        return result

    except Exception as e:
        result["status"] = "error"
        result["errors"].append(str(e))
        return result


def reset_demo_data() -> Dict[str, Any]:
    """
    Reset the demo environment by deleting and recreating the demo database.

    NEVER touches production data (data/local_memory.db, data/faiss_index.bin).
    Idempotent and safe to run repeatedly.
    """
    result = {"status": "success", "errors": []}

    try:
        # Remove demo database and FAISS index
        if DEMO_DB_PATH.exists():
            DEMO_DB_PATH.unlink()
        if DEMO_FAISS_PATH.exists():
            DEMO_FAISS_PATH.unlink()

        # Re-initialize from scratch
        return initialize_demo_data()

    except Exception as e:
        result["status"] = "error"
        result["errors"].append(str(e))
        return result


def get_demo_credentials() -> Dict[str, Any]:
    """Return demo login credentials for documentation."""
    return {
        "administrator": {
            "username": DEMO_ADMIN["username"],
            "password": DEMO_ADMIN["password"],
            "role": DEMO_ADMIN["role"],
            "display_name": DEMO_ADMIN["display_name"],
            "note": "DEMONSTRATION CREDENTIALS ONLY - NOT FOR PRODUCTION",
        },
        "teacher": {
            "username": DEMO_TEACHER["username"],
            "password": DEMO_TEACHER["password"],
            "role": DEMO_TEACHER["role"],
            "display_name": DEMO_TEACHER["display_name"],
            "note": "DEMONSTRATION CREDENTIALS ONLY - NOT FOR PRODUCTION",
        },
        "students": [
            {
                "username": s["username"],
                "password": s["password"],
                "role": s["role"],
                "display_name": s["display_name"],
                "note": "DEMONSTRATION CREDENTIALS ONLY - NOT FOR PRODUCTION",
            }
            for s in DEMO_STUDENTS
        ],
    }


def verify_demo_isolation() -> Dict[str, Any]:
    """Verify that demo storage is completely separate from production storage."""
    prod_db = _PROJECT_ROOT / "data" / "local_memory.db"
    prod_faiss = _PROJECT_ROOT / "data" / "faiss_index.bin"

    return {
        "demo_db_path": str(DEMO_DB_PATH),
        "demo_faiss_path": str(DEMO_FAISS_PATH),
        "prod_db_path": str(prod_db),
        "prod_faiss_path": str(prod_faiss),
        "demo_db_exists": DEMO_DB_PATH.exists(),
        "demo_faiss_exists": DEMO_FAISS_PATH.exists(),
        "prod_db_exists": prod_db.exists(),
        "prod_faiss_exists": prod_faiss.exists(),
        "paths_are_different": (
            str(DEMO_DB_PATH.resolve()) != str(prod_db.resolve())
            and str(DEMO_FAISS_PATH.resolve()) != str(prod_faiss.resolve())
        ),
    }


def get_demo_teacher_id(conn: sqlite3.Connection) -> Optional[str]:
    """Get the demo teacher user id."""
    row = conn.execute(
        "SELECT id FROM users WHERE username = ?",
        (DEMO_TEACHER["username"],)
    ).fetchone()
    return row["id"] if row else None


def get_demo_student_ids(conn: sqlite3.Connection) -> Dict[str, str]:
    """Get demo student usernames mapped to user ids."""
    result = {}
    for student in DEMO_STUDENTS:
        row = conn.execute(
            "SELECT id FROM users WHERE username = ?",
            (student["username"],)
        ).fetchone()
        if row:
            result[student["username"]] = row["id"]
    return result


def get_demo_course_id() -> str:
    """Return the demo course id."""
    return DEMO_COURSE_ID


def get_demo_material_source_path(filename: str) -> Optional[str]:
    """Find the source file path for a demo material."""
    for material in DEMO_MATERIALS:
        if material["filename"] == filename:
            path = material["source_path"]
            if os.path.exists(path):
                return path
    return None
