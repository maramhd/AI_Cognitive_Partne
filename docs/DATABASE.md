# AI Cognitive Partner V2 — Database Schema Documentation

**Phase 2A — Database Architecture**  
**Status:** Complete  
**Date:** 2026-11-18

---

## 1. Overview

The application uses SQLite as its primary persistence layer. There are two
runtime database modes:

- **Production**: `data/local_memory.db` (or `ACP_DATA_DIR`/local_memory.db)
- **Demo**: `data/demo/local_memory_demo.db` (isolated, never touches production)

FAISS vector indexes are stored alongside: `data/faiss_index.bin` (production)
and `data/demo/faiss_index_demo.bin` (demo).

**Production data is protected.** Migrations are never applied automatically on
startup and must be executed explicitly against isolated test databases first.

---

## 2. Schema Source of Truth

Database tables are created by three different initialization paths. This
section documents each and identifies which module is the source of truth for
each entity.

### 2.1 `src/vector_database/faiss_vector_db.py` — `_init_sqlite()`

Creates the vector store metadata schema. This is the source of truth for:

| Table | Description |
|-------|-------------|
| `documents` | Registered course documents (metadata, file hash, status) |
| `chunks` | Text chunks extracted from documents, with vector row_id mapping |
| `document_hashes` | Duplicate detection by file hash |
| `source_status` | Enabled/governance status per document |
| `images` | Extracted image metadata from documents |
| `courses` | Course records (course_id, title, owner, status) |

Migration `_migrate_schema()` adds columns (`institution_id`, `owner_user_id`,
`metadata`, `status` on `courses`; `course_id` on `documents`/`chunks`/
`source_status`; `governance_status` on `source_status`) and creates the
legacy-default course.

**Does NOT create:** `users`, `course_enrollments`, `assignments`,
`student_submissions`, `conversations`, `conversation_messages`.

### 2.4 Teacher diagnostics and prompt history

These additive tables are created by the feature services with
`CREATE TABLE IF NOT EXISTS`:

| Table | Description |
|-------|-------------|
| `course_concepts` | Teacher-defined concepts and evidence-matching keywords |
| `course_concept_criteria` | Optional teacher-defined learning criterion/definition |
| `course_units` / `course_lessons` | Ordered units and lessons within a course |
| `course_material_links` | Material placement, concept association, and teacher display name |
| `student_diagnostic_reports` | Immutable generated report snapshots, including prompt-version ID |
| `student_concept_reviews` | Append-only teacher decisions for each report concept |
| `student_report_review_history` | Append-only overall report decisions |
| `course_ai_prompts` | Saved prompt revisions scoped to a course, unit, lesson, or educational task |

### 2.5 Material catalog and version history

`src/courses/material_version_service.py` owns `material_versions` at
runtime: it creates the table with `CREATE TABLE IF NOT EXISTS` (matching
the demo schema) and upgrades older databases additively with guarded
`ALTER TABLE` additions of `lineage_id` and `course_id`. Rows are appended
on every material import and replacement; nothing ever deletes them.

`src/courses/material_catalog.py` stores the УМК classification inside
`documents.metadata` (mirrored into `course_materials.topic` /
`course_materials.description` / `course_materials.metadata` when those
columns exist) under these keys:

| Metadata key | Values |
|--------------|--------|
| `material_category` | One of `text_material`, `methodological_guide`, `recommendations`, `worked_example`, `learning_resource` |
| `material_session_type` | `lecture`, `practical`, `general` |
| `topic` | Free-text topic (max 200 chars) |
| `description` | Free-text description (max 2000 chars) |

No migration is applied automatically; the guarded statements run only when
the owning service is used, and never rewrite existing rows.

### 2.2 `src/memory/sqlite_memory.py` — `_create_tables()`

Creates the memory/conversation schema. This is the source of truth for:

| Table | Description | Constraints |
|-------|-------------|-------------|
| `conversation_turns` | Conversation messages (user/assistant) | — |
| `user_preferences` | Per-user/session key-value preferences | — |
| `document_metadata` | Uploaded document metadata | — |
| `session_summaries` | Session summary text | — |
| `users` | User accounts | `username` UNIQUE |
| `course_enrollments` | Student course enrollments | `UNIQUE(user_id, course_id)` |

**Does NOT create:** `courses`, `assignments`, `student_submissions`,
`conversations`, `conversation_messages`.

### 2.3 `demo_db_manager.py` — `_init_demo_schema()`

Creates the complete demo schema. This is the source of truth for demo-only
entities and provides the most complete schema:

| Table | Description |
|-------|-------------|
| `users` | User accounts (username UNIQUE) |
| `roles` | Role definitions |
| `courses` | Course records |
| `course_enrollments` | Enrollments (`UNIQUE(user_id, course_id)`) |
| `course_materials` | Document records (demo-specific) |
| `material_versions` | Document version history |
| `assignments` | Course assignments |
| `assignment_attachments` | Assignment file attachments |
| `student_submissions` | Student assignment submissions |
| `submission_files` | Submission file storage paths |
| `assessment_rubrics` | Grading rubric criteria |
| `ai_preliminary_assessments` | AI-generated preliminary assessments |
| `instructor_final_grades` | Instructor final grades |
| `conversations` | Conversation records |
| `conversation_messages` | Conversation messages |
| `selected_conversation_sources` | Selected sources per conversation |
| `student_learning_activity` | Student activity tracking |

---

## 3. Production vs Demo Schema Comparison

| Entity | Production DB | Demo DB | Source of Truth |
|--------|--------------|---------|-----------------|
| `users` | Yes (sqlite_memory.py) | Yes | Both (UNIQUE on username in both) |
| `course_enrollments` | Yes (sqlite_memory.py) | Yes | Both (UNIQUE on user_id, course_id in both) |
| `courses` | Yes (faiss_vector_db.py) | Yes | faiss_vector_db.py |
| `documents` | Yes | No | faiss_vector_db.py |
| `chunks` | Yes | No | faiss_vector_db.py |
| `source_status` | Yes | No | faiss_vector_db.py |
| `images` | Yes | No | faiss_vector_db.py |
| `assignments` | **No** | Yes | demo_db_manager.py |
| `student_submissions` | **No** | Yes | demo_db_manager.py |
| `conversations` | **No** | Yes | demo_db_manager.py |
| `conversation_messages` | **No** | Yes | demo_db_manager.py |
| `admin_activity_log` | No (created on demand by AdminService) | No | admin_service.py |

The application ensures the assignment, submission, conversation, and
diagnostic feature tables when the backend pipeline initializes. The existing
production database in this workspace contains the core assignment and
conversation tables; fresh or older databases should still be verified through
the database inventory and focused tests before use.

---

## 4. Constraint Audit

| Constraint | Production DB | Demo DB | Severity |
|------------|--------------|---------|----------|
| `UNIQUE(users.username)` | Yes (sqlite_memory.py) | Yes | — |
| `UNIQUE(course_enrollments.user_id, course_id)` | Yes (sqlite_memory.py) | Yes | — |
| `FOREIGN KEY(courses.owner_user_id → users.id)` | No | No | Medium |
| `FOREIGN KEY(course_enrollments.user_id → users.id)` | No | No | Medium |
| `FOREIGN KEY(course_enrollments.course_id → courses.course_id)` | No | No | Medium |
| `FOREIGN KEY(assignments.course_id → courses.course_id)` | N/A (table missing) | Yes | High |
| `FOREIGN KEY(student_submissions.assignment_id → assignments.assignment_id)` | N/A | Yes | High |

---

## 5. Migration Architecture

### 5.1 Design

The migration system lives in `src.core.migration` and provides:

- **`Migration`**: A versioned migration with `up_sql`, optional `down_sql`,
  and an optional `backup_before` flag.
- **`MigrationManager`**: Executes pending migrations in version order,
  records them in a `schema_migrations` history table, supports rollback,
  and validates schema consistency.

### 5.2 Migration History Table

```sql
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TEXT NOT NULL
);
```

### 5.3 Safety Rules

- Migrations are **never** applied automatically on application startup.
- Migrations are **never** executed against the production database without
  explicit approval.
- Each migration with `backup_before=True` triggers a timestamped database
  backup before execution.
- Migrations run inside a transaction; on failure, changes are rolled back.
- Rollback is supported only for migrations that define `down_sql`.

### 5.4 Proposed Migrations (Not Yet Applied)

The following migrations are designed but not yet applied to any database:

| Version | Description | SQL |
|---------|-------------|-----|
| `001` | Add UNIQUE index on `users.username` | `CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_unique ON users(username)` |
| `002` | Add UNIQUE index on `course_enrollments(user_id, course_id)` | `CREATE UNIQUE INDEX IF NOT EXISTS idx_enrollments_unique ON course_enrollments(user_id, course_id)` |
| `003` | Create missing `assignments` table | See `demo_db_manager.py` schema |
| `004` | Create missing `student_submissions` table | See `demo_db_manager.py` schema |
| `005` | Create missing `conversations` table | See `demo_db_manager.py` schema |
| `006` | Create missing `conversation_messages` table | See `demo_db_manager.py` schema |

These should be validated on isolated test databases before any production
consideration.

---

## 6. Commands

```bash
# Run all database-related tests
python tests/test_core_database.py
python tests/test_course_service.py
python tests/test_migration.py

# Verify imports
python -c "from src.core.migration import MigrationManager; print('OK')"
python -c "from src.courses.course_service import CourseService; print('OK')"
```

## 7. Production data location and backup

Normal sign-in uses `data/local_memory.db`; set `ACP_DATA_DIR` to move the
production store. Course source files and the FAISS index live under the same
data directory. Stop the application and back up the complete data directory,
not the SQLite file alone, so the vector index and source files stay consistent.
Restore only after preserving the current directory and while the application
is stopped.
