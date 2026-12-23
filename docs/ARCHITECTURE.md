# AI Cognitive Partner V2 — Architecture Documentation

**Phase 2A — Course Services, Database Architecture and Persistence Consolidation**  
**Status:** Complete  
**Date:** 2026-11-18  
**Phase 1:** Complete (foundation: config, database, exceptions, logging, AuthenticationService, ConversationService)

---

## 1. Overview

The AI Cognitive Partner V2 is a modular monolith Streamlit application providing
an AI-powered educational platform with student, teacher, and administrator roles.
It supports course management, document upload and retrieval, RAG-based AI question
answering, assignment submission and grading, and conversation memory — all running
locally via Ollama, FAISS, and SQLite.

**Core design principles:**
- Separation of concerns: UI, business logic, data access, AI orchestration, infrastructure
- Modular design: each module has a single clear responsibility
- No circular imports, no duplicated implementations
- Centralized configuration: all environment variables consumed from one module
- Secure by default: no secrets in logs, no path traversal, parameterized SQL queries
- Backward compatibility: existing modules and APIs preserved

---

## 2. Target Logical Structure

```
src/
    core/           # Infrastructure: config, database, exceptions, logging, migrations
    users/          # AuthenticationService (auth, registration, enrollment, access)
    courses/        # CourseService (course CRUD, enrollment, access) + CourseMaterialService (documents)
    conversations/  # ConversationService (conversation CRUD, messages)
    assignments/    # AssignmentService (assignments, submissions, grading, rubrics)
    ai/
        llm/        # LocalLLM (Ollama + Transformers backends)
        embeddings/ # EmbeddingGenerator (E5 + BGE + hash fallback)
        rag/        # RAGGenerator (retrieval + generation pipeline)
        retrieval/  # (part of FAISSVectorStore)
        prompts/    # (system prompts embedded in RAGGenerator)
    document_processing/  # UnifiedDocumentProcessor + format-specific processors
    memory/         # NotebookMemoryLayer + SQLiteMemoryBackend (conversation memory)
    security/       # security.py (file validation, path traversal, SQL injection)
    vector_database/# FAISSVectorStore (FAISS index + SQLite metadata)
    multimedia/     # Image/OCR processing
    nlp/            # (planned, not implemented in Phase 2A)
    analytics/      # (planned, not implemented in Phase 2A)
ui/
    components/     # Reusable UI components (design system)
    pages/          # Page renderers (welcome, dashboards, workspace, admin, etc.)
    layouts/        # Layout shell (navbar, sidebar)
tests/              # Unit and integration tests
docs/               # Architecture and operational documentation
scripts/            # Utility scripts
```

---

## 3. Module Responsibilities

### 3.1 Core Infrastructure (`src/core/`)

| Module | Responsibility |
|--------|---------------|
| `config.py` | Centralized configuration. Reads all environment variables from `.env`/OS. Provides typed accessors. Never exposes secrets. |
| `database.py` | Centralized SQLite connection factory. Consistent row_factory, timeout, WAL mode, foreign keys. Context-managed `DatabaseConnection`. |
| `exceptions.py` | Custom exception hierarchy (`ACPError` base). UI layers catch these and display user-safe messages. |
| `logging.py` | Centralized logging configuration. Called once at startup. Modules use `get_logger(__name__)`. |
| `migration.py` | Versioned database migration system. Migration history tracking, transactional execution, backup/rollback, idempotency checks. |

### 3.2 Users & Authentication (`src/users/`)

| Module | Responsibility |
|--------|---------------|
| `authentication_service.py` | `AuthenticationService` class wrapping `src.security.user_manager`. Auth, registration (student-only), user lookup, status management, enrollment, course access, admin bootstrap. |

### 3.3 Courses (`src/courses/`)

| Module | Responsibility |
|--------|---------------|
| `course_service.py` | `CourseService`. Centralized course business logic: CRUD, enrollment/un-enrollment, access checks (student enrollment, teacher ownership, admin), course listing. Reuses `AdminService`, `AuthenticationService`, and `FAISSVectorStore` without duplicating their logic. |
| `course_material_service.py` | `CourseMaterialService`. Document import/processing (upload → validation → extraction → chunking → embedding → FAISS indexing → persistence). Material governance (approve/reject/publish/unpublish). Student material access (enrollment + publication gating). File persistence with path traversal protection. |

### 3.4 Conversations (`src/conversations/`)

| Module | Responsibility |
|--------|---------------|
| `conversation_service.py` | `ConversationService`. Conversation CRUD, message save/retrieve, conversation ownership verification. Moves database logic out of UI pages. |

### 3.5 Assignments (`src/assignments/`)

| Module | Responsibility |
|--------|---------------|
| `assignment_service.py` | `AssignmentService`. Assignment CRUD, student submissions, AI preliminary assessments, instructor final grades, rubrics, access control (student enrollment, teacher ownership). |

### 3.6 AI Stack (`src/ai/`)

| Module | Responsibility |
|--------|---------------|
| `llm/local_llm.py` | `LocalLLM`. Unified LLM interface (Ollama preferred, Transformers fallback). Never downloads models. |
| `embeddings/embedding_generator.py` | `EmbeddingGenerator`. E5 primary, BGE fallback, hash fallback. Query/passage prefixes. |
| `generation/rag.py` | `RAGGenerator`. Query embedding → vector retrieval → context formatting → LLM generation → citation validation. Grounding refusal guardrail. |
| `vector_database/faiss_vector_db.py` | `FAISSVectorStore`. FAISS CPU index + SQLite metadata. Document/chunk management, search with filters, backup/restore, consistency checks. |
| `document_processing/` | `UnifiedDocumentProcessor` + format processors (PDF, TXT, MD, DOCX, PPTX, XLSX, CSV, images, video). |

### 3.7 Memory (`src/memory/`)

| Module | Responsibility |
|--------|---------------|
| `memory_layer.py` | `NotebookMemoryLayer`. Conversation memory (local SQLite by default, Zep Cloud compatible). User preferences, document metadata, session summaries. |
| `sqlite_memory.py` | `SQLiteMemoryBackend`. Local SQLite storage for conversation turns, preferences, document metadata. |

### 3.8 Security (`src/security/`)

| Module | Responsibility |
|--------|---------------|
| `security.py` | File validation (extension, size, sanitization), path traversal protection, SQL injection protection, prompt injection protection. |
| `user_manager.py` | User CRUD, authentication (PBKDF2-HMAC-SHA256), enrollment, course access, administrator bootstrap. |
| `admin_service.py` | `AdminService`. Administrator-only course CRUD, enrollment management, activity logging. |

### 3.9 UI (`ui/`)

| Module | Responsibility |
|--------|---------------|
| `components.py` | Reusable UI components (buttons, inputs, cards, badges, tables, notices). Pure presentation, no business logic. |
| `layout.py` | Layout shell (navbar, sidebar, `layout_shell` wrapper). |
| `navigation.py` | Role-based navigation structure, session state, routing helpers. |
| `design_tokens.py` | Design system tokens (colors, typography, spacing, CSS). |
| `pages/` | Page renderers: welcome (auth), teacher_dashboard, course_management, assignments_evaluations, students_analytics, student_dashboard, my_learning, student_submissions, ai_workspace, admin_dashboard, admin_users, admin_courses, admin_system. |

### 3.10 Image understanding (`src/image_processing/`)

`OCRProcessor` retains full-page and supplemental OCR passes, then enlarges
detected diagram panels for a focused text pass. OCR words and text regions keep
pixel and normalized coordinates. Panel boundaries and visible arrowheads are
measured from image pixels; labels remain linked to OCR evidence, and uncertain
text is not silently promoted to fact.

The installed Moondream model is used for a short caption rather than treated as
a structured-JSON generator. Raw model output and Ollama completion metadata are
retained; malformed model structures do not become component or relationship
claims. The image chunk also includes a sourced academic explanation, learning
points, discussion questions, and evidence-bounded follow-up context for the
existing retrieval/chat workflow. No image-specific database schema is needed.

---

## 4. Dependency Map

```
app.py
├── ui.components.inject_design_system
├── ui.navigation (init_ui_state, is_authenticated, current_role, etc.)
├── ui.layout.layout_shell
├── ui.pages (welcome, teacher_dashboard, course_management, ...)
├── src.core.config (data_dir, models_dir, cache_dir, ...)
├── src.core.logging (configure_logging, get_logger)
├── src.document_processing.unified_processor.UnifiedDocumentProcessor
├── src.embeddings.embedding_generator.EmbeddingGenerator
├── src.courses.course_material_service.CourseMaterialService
├── src.vector_database.faiss_vector_db.FAISSVectorStore
├── src.llm.local_llm.LocalLLM
├── src.generation.rag.RAGGenerator
└── src.memory.memory_layer.NotebookMemoryLayer

src/users/authentication_service.py
├── src.core.database (connect, production_db_path, demo_db_path)
├── src.core.exceptions
└── src.security.user_manager

src/conversations/conversation_service.py
├── src.core.database (connect)
├── src.core.exceptions
└── src.security.user_manager (has_course_access)

src/core/migration.py
├── src.core.database (connect)
├── src.core.exceptions

src/courses/course_service.py
├── src.core.database (connect)
├── src.core.exceptions
├── src.security.admin_service.AdminService
└── src.users.authentication_service.AuthenticationService

src/courses/course_material_service.py
├── src.document_processing.unified_processor.UnifiedDocumentProcessor
├── src.embeddings.embedding_generator.EmbeddingGenerator
├── src.security.security (validate_upload, sanitize_filename, DEFAULT_MAX_FILE_SIZE)
└── src.vector_database.faiss_vector_db.FAISSVectorStore

src/generation/rag.py
├── src.embeddings.embedding_generator.EmbeddingGenerator
├── src.vector_database.faiss_vector_db.FAISSVectorStore
├── src.llm.local_llm.LocalLLM
└── src.security.user_manager (has_course_access)

src/vector_database/faiss_vector_db.py
├── faiss, numpy, sqlite3

src/memory/memory_layer.py
└── src.memory.sqlite_memory.SQLiteMemoryBackend

src/security/admin_service.py
└── sqlite3

ui/pages/ai_workspace.py
├── ui.components
├── ui.navigation
├── src.security.user_manager (has_course_access)
└── src.conversations.conversation_service.ConversationService

ui/pages/welcome.py
├── ui.components
├── ui.navigation
└── src.security.user_manager (authenticate_user, create_user, get_user_by_username)

ui/pages/course_management.py
├── ui.components
├── ui.navigation
└── src.courses.course_service.CourseService

ui/pages/admin_courses.py
├── ui.components
├── ui.navigation
├── src.security.admin_service.AdminService
├── src.security.user_manager (list_users)
└── src.courses.course_service.CourseService
```

**No circular imports exist.**

---

## 5. Data Flow

### 5.1 Authentication Flow
1. User enters credentials on `ui/pages/welcome.py`
2. `welcome.py` calls `AuthenticationService.authenticate()` (or `register_student()`)
3. Service delegates to `src.security.user_manager` functions
4. On success, `ui.navigation.set_user()` stores session state and routes to landing page

### 5.2 Document Upload Flow
1. Teacher uploads file in `ai_workspace.py` or `course_management.py`
2. `CourseMaterialService.import_document()` validates, persists, extracts, chunks
3. `EmbeddingGenerator.generate_embeddings()` creates vectors
4. `FAISSVectorStore.insert_embeddings()` indexes vectors + stores metadata in SQLite
5. Document governance: pending_review → approved → published

### 5.3 RAG Q&A Flow
1. Student asks question in `ai_workspace.py` chat panel
2. `RAGGenerator.generate_response()` checks course access
3. Query embedded via `EmbeddingGenerator.generate_query_embedding()`
4. `FAISSVectorStore.search()` retrieves relevant chunks (course-filtered, approved-only)
5. Context formatted with citations, LLM generates answer
6. Citation validation, response returned with sources
7. `ConversationService.save_message()` persists user + assistant messages

### 5.4 Assignment Flow
1. Teacher creates assignment via `AssignmentService.create_assignment()`
2. Student submits via `AssignmentService.submit_assignment()` (enrollment + deadline checks)
3. Teacher grades via `AssignmentService.create_or_update_final_grade()`

---

## 6. Security Model

- **Authentication:** PBKDF2-HMAC-SHA256 with 16-byte salt, 200k iterations
- **Authorization:** Role-based (student/teacher/administrator), course enrollment checks
- **File security:** Extension allowlist, size limits, path traversal protection, filename sanitization
- **SQL security:** Parameterized queries throughout, no string interpolation in SQL
- **Prompt injection:** Document text sanitized before inclusion in LLM prompts
- **Data isolation:** Demo mode uses separate DB and FAISS paths under `data/demo/`
- **Secret handling:** No secrets logged, API keys read-only from environment

---

## 7. Configuration

All configuration is centralized in `src.core.config` and read from environment variables
(`.env` loaded by `python-dotenv` in `app.py`). Key settings:

| Setting | Env Var | Default |
|---------|---------|---------|
| LLM model | `LOCAL_LLM_MODEL` | `qwen3:1.7b` |
| Ollama host | `OLLAMA_HOST` | `http://localhost:11434` |
| Embedding model | `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` |
| Embedding dimension | `EMBEDDING_DIMENSION` | `384` |
| Vector index path | `VECTOR_INDEX_PATH` | `./data/faiss_index.bin` |
| Vector metadata DB | `VECTOR_METADATA_DB` | `./data/local_memory.db` |
| Data directory | `ACP_DATA_DIR` | `./data` |
| Max file size (MB) | `MAX_FILE_SIZE_MB` | `50` |
| Log level | `ACP_LOG_LEVEL` | `INFO` |
| Log file | `ACP_LOG_FILE` | (none) |

---

## 8. Technical Debt & Architectural Risks

### 8.1 Resolved in Phase 1

| Issue | Resolution |
|-------|-----------|
| Scattered `os.getenv()` calls | Centralized in `src.core.config` |
| Duplicated `_conn()`/`_get_connection()` in 5+ modules | Centralized in `src.core.database.connect()` + `DatabaseConnection` |
| Inconsistent logging (`logging.basicConfig()` in multiple modules) | Centralized in `src.core.logging.configure_logging()` + `get_logger()` |
| No AuthenticationService class | Created `src.users.authentication_service.AuthenticationService` |
| UI pages contained direct sqlite3 logic | Moved to `src.conversations.conversation_service.ConversationService` |
| No standard exception hierarchy | Created `src.core.exceptions` with `ACPError` base |

### 8.1b Resolved in Phase 2A

| Issue | Resolution |
|-------|-----------|
| Direct sqlite3 calls in `ui/pages/course_management.py` (_render_enrollment, _create_course) | Moved to `src.courses.course_service.CourseService` |
| Direct sqlite3 calls in `ui/pages/admin_courses.py` (_list_all_courses, _list_course_students) | Moved to `src.courses.course_service.CourseService` |
| No centralized CourseService | Created `src.courses.course_service.CourseService` |
| No versioned migration mechanism | Created `src.core.migration.MigrationManager` with `Migration` dataclass |

### 8.2 Remaining Technical Debt

| Issue | Location | Severity | Notes |
|-------|----------|----------|-------|
| No UNIQUE constraint on `users.username` | Production DB schema | Medium | Documented in PHASE1_REPORT.md |
| No UNIQUE constraint on `course_enrollments(user_id, course_id)` | Production DB schema | Medium | Documented in PHASE1_REPORT.md |
| Missing FOREIGN KEY constraints | Production DB schema | Low | Documented in PHASE1_REPORT.md |
| Missing tables in production DB (`assignments`, `student_submissions`, etc.) | Production DB schema | High | Referenced by code but absent; demo DB has them |
| Multiple database schema creators | `faiss_vector_db.py`, `sqlite_memory.py`, `demo_db_manager.py` | Medium | Each creates its own tables; potential for schema drift |
| `ai_workspace.py` still uses `has_course_access` directly from `user_manager` | `ui/pages/ai_workspace.py` | Low | Could be moved to `AuthenticationService` |

### 8.3 Architectural Risks

| Risk | Mitigation |
|------|-----------|
| FAISS index and SQLite metadata can become inconsistent | `consistency_check()` available; recovery workflow documented |
| Ollama not running degrades AI Q&A | App degrades gracefully; document processing/retrieval still work |
| Embedding model mismatch between stored vectors and query | RAGGenerator checks compatibility and refuses cross-model queries |
| Large file uploads may timeout | 50MB limit; processing is synchronous |

---

## 9. Phase 1 Deliverables

| Deliverable | Status |
|-------------|--------|
| Architecture assessment | Complete |
| Documented current architecture | Complete (this document) |
| Improved project structure | `src/core/`, `src/users/`, `src/conversations/` added |
| Code duplication removed | Database connections, config, logging centralized |
| Separation of UI, services, AI, persistence | ConversationService moved DB logic out of UI |
| Dependency map | Complete (Section 4) |
| Technical debt & risks | Complete (Section 8) |
| Architecture documentation | Complete (this document) |
| Focused tests | 46 new tests across 4 test files (Phase 1) |

### 9.1 Phase 2A Deliverables

| Deliverable | Status |
|-------------|--------|
| CourseService (`src/courses/course_service.py`) | Complete |
| Direct DB calls removed from `course_management.py` | Complete |
| Direct DB calls removed from `admin_courses.py` | Complete |
| Migration mechanism (`src/core/migration.py`) | Complete |
| Database schema audit documented | Complete (docs/DATABASE.md) |
| Course service tests | 17 tests in `tests/test_course_service.py` |
| Migration tests | 9 tests in `tests/test_migration.py` |
| Architecture documentation updated | Complete (this document) |


---

## 10. Recommended Next Phase (Phase 2)

1. Apply database schema migrations to production DB (UNIQUE constraints, FK constraints, missing tables)
2. Consolidate schema creation into a single migration module
3. Move remaining direct sqlite3 calls from UI pages to services (`course_management.py` enrollment)
4. Add `CourseService` for course CRUD (currently split between `AdminService` and `FAISSVectorStore`)
5. Add integration tests for end-to-end workflows
6. Consider adding OpenTelemetry or structured logging for observability

---

## 11. Commands

```bash
# Run the application
streamlit run app.py

# Run all tests
python tests/test_functional.py
python tests/test_authentication_service.py
python tests/test_conversation_service.py
python tests/test_core_config.py
python tests/test_core_database.py

# Verify imports
python -c "import app; print('OK')"
python -c "import ui.pages.ai_workspace; print('OK')"
```
