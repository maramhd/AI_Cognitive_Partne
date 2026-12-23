import os
import logging
import uuid
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

from src.core.config import configure_project_runtime_paths

project_runtime_paths = configure_project_runtime_paths(PROJECT_ROOT)
project_temp_dir = project_runtime_paths["TEMP_DIR"]
for temp_variable in ("TEMP", "TMP", "TMPDIR"):
    os.environ[temp_variable] = str(project_temp_dir)

import tempfile

tempfile.tempdir = str(project_temp_dir)

import streamlit as st

os.environ.setdefault("WHISPER_MODEL_SIZE", "tiny")
os.environ.setdefault("WHISPER_CPU_THREADS", "1")
os.environ.setdefault("WHISPER_COMPUTE_TYPE", "int8")

# Centralized configuration and logging
from src.core.config import (
    data_dir,
    models_dir,
    cache_dir,
    temp_dir,
    logs_dir,
    backups_dir,
    validate as validate_config,
    summary as config_summary,
)
from src.core.logging import configure_logging, get_logger

# Safety: ensure new tables exist on production/demo DB without modifying data
from src.security.incident_service import ensure_incident_tables
from src.courses.course_ai_prompt_service import ensure_course_ai_prompt_tables
from src.courses.knowledge_version_service import ensure_knowledge_version_tables
from src.courses.audio_recording_service import ensure_audio_tables
from src.analytics.activity_service import ensure_activity_tables
from src.analytics.assessment_service import ensure_assessment_tables
from src.assessment.diagnostic_service import ensure_diagnostic_tables

configure_logging()
logger = get_logger(__name__)

# Validate configuration (non-fatal: logs a warning if invalid)
try:
    validate_config()
except Exception as exc:  # pragma: no cover - config issues are surfaced in UI
    logger.warning("Configuration validation warning: %s", exc)

# Project paths (from centralized config, backward-compatible names retained)
DATA_DIR = data_dir()
MODELS_DIR = models_dir()
CACHE_DIR = cache_dir()
TEMP_DIR = temp_dir()
LOGS_DIR = logs_dir()
BACKUPS_DIR = backups_dir()

for d in [DATA_DIR, MODELS_DIR, CACHE_DIR, TEMP_DIR, LOGS_DIR, BACKUPS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logger.info("Configuration loaded: %s", config_summary())

st.set_page_config(
    page_title="AI Cognitive Partner V2",
    layout="wide",
    initial_sidebar_state="auto",
)

# Design system (light theme)
from ui.components import inject_design_system  # noqa: E402
inject_design_system()


# ---------------------------------------------------------------------------
# Demo mode path resolution
# ---------------------------------------------------------------------------

def get_active_db_path() -> str:
    """Return the single primary SQLite database path."""
    return str(DATA_DIR / "local_memory.db")


def get_active_faiss_path() -> str:
    """Return the FAISS index paired with the primary database."""
    return str(DATA_DIR / "faiss_index.bin")


def get_active_data_dir() -> str:
    """Return the one primary data directory."""
    return str(DATA_DIR)


# ---------------------------------------------------------------------------
# Core table initialization (safe: CREATE IF NOT EXISTS only, no data changes)
# ---------------------------------------------------------------------------

def _ensure_core_tables(db_path: str) -> None:
    """Create all core application tables if they do not already exist.

    This is idempotent and never modifies existing data. It ensures that
    tables referenced by application code (assignments, submissions,
    conversations, course_materials, etc.) exist in both demo and
    production databases.
    """
    import sqlite3

    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS course_materials (
                doc_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                file_size INTEGER,
                source_type TEXT,
                total_pages INTEGER DEFAULT 0,
                uploaded_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'processing',
                governance_status TEXT NOT NULL DEFAULT 'pending_review',
                publication_status TEXT NOT NULL DEFAULT 'draft',
                topic TEXT,
                description TEXT,
                metadata TEXT,
                chunk_count INTEGER DEFAULT 0,
                FOREIGN KEY (course_id) REFERENCES courses(course_id)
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

            CREATE TABLE IF NOT EXISTS assignment_concept_links (
                assignment_id TEXT PRIMARY KEY,
                concept_id TEXT NOT NULL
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

            CREATE INDEX IF NOT EXISTS idx_course_materials_course ON course_materials(course_id);
            CREATE INDEX IF NOT EXISTS idx_course_materials_governance ON course_materials(governance_status);
            CREATE INDEX IF NOT EXISTS idx_course_materials_publication ON course_materials(publication_status);
            CREATE INDEX IF NOT EXISTS idx_assignments_course ON assignments(course_id);
            CREATE INDEX IF NOT EXISTS idx_submissions_assignment ON student_submissions(assignment_id);
            CREATE INDEX IF NOT EXISTS idx_submissions_student ON student_submissions(student_id);
            CREATE INDEX IF NOT EXISTS idx_conversations_student ON conversations(student_id);
            CREATE INDEX IF NOT EXISTS idx_conversations_course ON conversations(course_id);
            CREATE INDEX IF NOT EXISTS idx_messages_conversation ON conversation_messages(conversation_id);
        """)
        conn.commit()
        logger.info("Core tables ensured at %s", db_path)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def init_session_state():
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "sources" not in st.session_state:
        st.session_state.sources = []
    if "selected_sources" not in st.session_state:
        st.session_state.selected_sources = set()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "pipeline_initialized" not in st.session_state:
        st.session_state.pipeline_initialized = False
    if "processed_hashes" not in st.session_state:
        st.session_state.processed_hashes = set()
    if "selected_course" not in st.session_state:
        st.session_state.selected_course = None
    if "current_video" not in st.session_state:
        st.session_state.current_video = None
    if "workspace_id" not in st.session_state:
        st.session_state.workspace_id = str(uuid.uuid4())[:8]
    # Persist auth user across reruns - critical for maintaining login state
    # Uses the same key format as navigation.py: KEY_AUTH_USER = "auth_user"
    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = {}
    # Persist role across reruns
    if "user_role" not in st.session_state:
        st.session_state.user_role = ""


# ---------------------------------------------------------------------------
# Pipeline initialization (backend — supports demo mode)
# ---------------------------------------------------------------------------
def initialize_pipeline():
    if st.session_state.pipeline_initialized:
        return True
    if st.session_state.get("pipeline_error"):
        return False
    try:
        with st.spinner("Initializing AI Cognitive Partner V2..."):
            from src.document_processing.unified_processor import UnifiedDocumentProcessor
            from src.embeddings.embedding_generator import EmbeddingGenerator
            from src.courses.course_material_service import CourseMaterialService
            from src.vector_database.faiss_vector_db import FAISSVectorStore
            from src.llm.local_llm import LocalLLM
            from src.generation.rag import RAGGenerator
            from src.memory.memory_layer import NotebookMemoryLayer

            # Use demo paths if in demo mode, otherwise production paths
            index_path = get_active_faiss_path()
            meta_db_path = get_active_db_path()
            data_dir = get_active_data_dir()

            vector_db = FAISSVectorStore(
                index_path=index_path,
                meta_db_path=meta_db_path,
                embedding_dim=384,
            )

            # Ensure a default course exists for backward compatibility
            if not st.session_state.get("acp_demo_mode", False):
                vector_db.ensure_course("legacy-default", title="Legacy Default Course")

            # Safety: ensure incident, AI-prompt, knowledge-version, and audio
            # recording tables exist (no data modification - CREATE IF NOT EXISTS only).
            try:
                ensure_incident_tables(meta_db_path)
                ensure_course_ai_prompt_tables(meta_db_path)
                ensure_knowledge_version_tables(meta_db_path)
                ensure_audio_tables(meta_db_path)
                ensure_activity_tables(meta_db_path)
                ensure_assessment_tables(meta_db_path)
                ensure_diagnostic_tables(meta_db_path)
                _ensure_core_tables(meta_db_path)
            except Exception as _tbl_err:
                logger.warning("Safety table creation skipped: %s", _tbl_err)

            doc_processor = UnifiedDocumentProcessor()
            embedding_generator = EmbeddingGenerator()
            if embedding_generator.get_embedding_dimension() != vector_db.embedding_dim:
                raise RuntimeError(
                    "The active embedding dimension does not match the FAISS index."
                )

            course_material_service = CourseMaterialService(
                vector_store=vector_db,
                embedding_generator=embedding_generator,
                data_dir=data_dir,
                document_processor=doc_processor,
            )

            llm = LocalLLM()
            rag_generator = RAGGenerator(
                embedding_generator=embedding_generator,
                vector_db=vector_db,
                llm=llm,
            )

            # Get authenticated user id for memory layer
            auth_user = st.session_state.get("auth_user") or {}
            user_id = auth_user.get("id", "v2_user")

            memory = NotebookMemoryLayer(
                db_path=meta_db_path,
                user_id=user_id,
                session_id=st.session_state.session_id,
                create_new_session=False,
            )

            st.session_state.pipeline = {
                "doc_processor": doc_processor,
                "embedding_generator": embedding_generator,
                "vector_db": vector_db,
                "course_material_service": course_material_service,
                "llm": llm,
                "rag_generator": rag_generator,
                "memory": memory,
                "db_path": meta_db_path,
                "faiss_path": index_path,
                "data_dir": data_dir,
            }
            st.session_state.pipeline_initialized = True
            return True
    except Exception as e:
        st.session_state.pipeline_error = str(e)
        st.error(f"Failed to initialize: {str(e)}")
        logger.error(f"Init error: {e}", exc_info=True)
        return False


# ---------------------------------------------------------------------------
# File processing (backend — supports demo mode)
# ---------------------------------------------------------------------------
def process_uploaded_files(uploaded_files):
    if not st.session_state.pipeline:
        return
    from ui.navigation import current_role
    if current_role() not in ("teacher", "administrator"):
        st.error("Only teachers and administrators can upload course materials.")
        return
    service = st.session_state.pipeline["course_material_service"]
    course_id = st.session_state.get("selected_course")
    if not course_id:
        st.error("Select a course before uploading materials.")
        return
    with st.spinner(f"Processing {len(uploaded_files)} file(s)..."):
        for uploaded_file in uploaded_files:
            try:
                result = service.import_document(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    course_id,
                )
                if result["status"] == "duplicate_other_course":
                    st.warning(result["message"])
                elif result["status"] == "duplicate":
                    st.info(result["message"])
                else:
                    st.success(result["message"])
            except Exception as error:
                st.error(f"Failed to process {uploaded_file.name}: {error}")
                logger.error(
                    "Material processing failed for %s: %s",
                    uploaded_file.name,
                    error,
                    exc_info=True,
                )


def remove_source(name, doc_id=None):
    pipeline = st.session_state.get("pipeline")
    if pipeline:
        vdb = pipeline.get("vector_db")
        if vdb:
            try:
                if doc_id:
                    doc = next((d for d in vdb.list_documents() if d.get("doc_id") == doc_id), None)
                    if doc and doc.get("filename") == name:
                        vdb.delete_document(doc_id)
                    else:
                        for doc in vdb.list_documents():
                            if doc.get("filename") == name:
                                vdb.delete_document(doc["doc_id"])
                else:
                    for doc in vdb.list_documents():
                        if doc.get("filename") == name:
                            vdb.delete_document(doc["doc_id"])
            except Exception as e:
                logger.error(f"Vector deletion error for {name}: {e}", exc_info=True)
        mem = pipeline.get("memory")
        if mem:
            try:
                mem.delete_document_metadata(name)
            except Exception as e:
                logger.error(f"Memory metadata deletion error for {name}: {e}", exc_info=True)

    for src in st.session_state.sources:
        if src.get("name") == name and src.get("hash"):
            st.session_state.processed_hashes.discard(src["hash"])

    st.session_state.sources = [s for s in st.session_state.sources if not (s.get("name") == name and (doc_id is None or s.get("doc_id") == doc_id))]
    st.session_state.selected_sources.discard(name)


# ---------------------------------------------------------------------------
# Page rendering
# ---------------------------------------------------------------------------
def _render_page(page: str) -> None:
    """Dispatch to the registered page module."""
    from ui.pages import (
        welcome,
        teacher_dashboard,
        course_management,
        lesson_generator,
        assignments_evaluations,
        students_analytics,
        student_diagnostic_report,
        student_dashboard,
        student_learning_dashboard,
        my_learning,
        student_submissions,
        ai_workspace,
        admin_dashboard,
        admin_users,
        admin_courses,
        admin_system,
        profile_settings,
    )

    registry = {
        "welcome": welcome.render,
        "teacher_dashboard": teacher_dashboard.render,
        "course_management": course_management.render,
        "lesson_generator": lesson_generator.render,
        "assignments_evaluations": assignments_evaluations.render,
        "students_analytics": students_analytics.render,
        "student_diagnostic_report": student_diagnostic_report.render,
        "student_dashboard": student_dashboard.render,
        "student_learning_dashboard": student_learning_dashboard.render,
        "my_learning": my_learning.render,
        "student_submissions": student_submissions.render,
        "ai_workspace": ai_workspace.render,
        "admin_dashboard": admin_dashboard.render,
        "admin_users": admin_users.render,
        "admin_courses": admin_courses.render,
        "admin_system": admin_system.render,
        "profile_settings": profile_settings.render,
    }
    renderer = registry.get(page, welcome.render)
    if page == "ai_workspace":
        ai_workspace.render(
            pipeline=st.session_state.get("pipeline"),
            process_files_fn=process_uploaded_files,
            remove_source_fn=remove_source,
        )
    elif page in {"course_management", "lesson_generator", "my_learning", "admin_courses", "admin_system"}:
        renderer(pipeline=st.session_state.get("pipeline"))
    else:
        renderer()


def main():
    # Backend session state
    init_session_state()

    # UI session state (role, page, user)
    from ui.navigation import (
        init_ui_state,
        is_authenticated,
        current_page,
        current_role,
        page_allowed,
        ROLE_LANDING_PAGE,
        navigate,
    )
    init_ui_state()

    # Route
    from ui.layout import layout_shell

    if not is_authenticated():
        from ui.pages.welcome import render as welcome_render
        layout_shell(None, welcome_render)
        return

    role = current_role()
    page = current_page()
    if not page_allowed(role, page):
        page = ROLE_LANDING_PAGE.get(role, "welcome")
        navigate(page)

    # Lazy-initialize the backend pipeline only when entering pages that need it.
    if page in {"ai_workspace", "course_management", "lesson_generator", "my_learning", "admin_courses"}:
        initialize_pipeline()

    # Role shell (topbar + sidebar + content)
    layout_shell(role, lambda: _render_page(page))

if __name__ == "__main__":
    main()
