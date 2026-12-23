"""
Assignment, submission, and assessment service for the AI Cognitive Partner Platform.

Handles:
- Assignment creation and management
- Student submissions
- AI preliminary assessments
- Instructor final grades
- Submission status lifecycle

All data is stored in the active database (demo or production).
"""

import hashlib
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.security.security import validate_upload, sanitize_filename


def ensure_assignment_concept_tables(db_path: str) -> None:
    """Ensure additive schema for explicit task-to-learning-concept mapping."""
    from src.assessment.concept_map_service import ensure_concept_map_tables
    ensure_concept_map_tables(db_path)
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS assignment_concept_links (
                assignment_id TEXT PRIMARY KEY,
                concept_id TEXT NOT NULL
            )"""
        )
        conn.commit()


class AssignmentService:
    """Service for managing assignments, submissions, and assessments."""

    def __init__(self, db_path: str, data_dir: str):
        self.db_path = db_path
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        ensure_assignment_concept_tables(db_path)

    # ------------------------------------------------------------------
    # Connection helper
    # ------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def list_course_concepts(self, course_id: str) -> List[Dict[str, Any]]:
        """List concepts available to link to an assignment."""
        from src.assessment.concept_map_service import list_concepts
        return list_concepts(self.db_path, course_id)

    def get_assignment_concept(self, assignment_id: str) -> Optional[Dict[str, Any]]:
        conn = self._conn()
        try:
            row = conn.execute(
                """SELECT l.concept_id, c.course_id, c.concept_name,
                          COALESCE(cc.learning_criterion, '') AS learning_criterion
                   FROM assignment_concept_links l
                   JOIN assignments a ON a.assignment_id = l.assignment_id
                   JOIN course_concepts c
                     ON c.concept_id = l.concept_id AND c.course_id = a.course_id
                   LEFT JOIN course_concept_criteria cc
                     ON cc.concept_id = c.concept_id AND cc.course_id = c.course_id
                   WHERE l.assignment_id = ?""",
                (assignment_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def set_assignment_concept(
        self, assignment_id: str, concept_id: Optional[str]
    ) -> None:
        """Persist or clear the course concept explicitly assessed by a task."""
        conn = self._conn()
        try:
            assignment = conn.execute(
                "SELECT course_id FROM assignments WHERE assignment_id = ?",
                (assignment_id,),
            ).fetchone()
            if not assignment:
                raise ValueError("Assignment not found.")
            if not concept_id:
                conn.execute(
                    "DELETE FROM assignment_concept_links WHERE assignment_id = ?",
                    (assignment_id,),
                )
            else:
                concept = conn.execute(
                    "SELECT 1 FROM course_concepts WHERE concept_id = ? AND course_id = ?",
                    (concept_id, assignment["course_id"]),
                ).fetchone()
                if not concept:
                    raise ValueError("The concept must belong to the assignment's course.")
                conn.execute(
                    """INSERT INTO assignment_concept_links (assignment_id, concept_id)
                       VALUES (?, ?) ON CONFLICT(assignment_id) DO UPDATE SET
                       concept_id = excluded.concept_id""",
                    (assignment_id, concept_id),
                )
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Assignment CRUD
    # ------------------------------------------------------------------
    def create_assignment(
        self,
        course_id: str,
        title: str,
        description: str,
        requirements: str,
        deadline: Optional[str] = None,
        status: str = "published",
    ) -> str:
        """Create a new assignment. Returns assignment_id."""
        if status not in {"draft", "published", "closed", "archived"}:
            raise ValueError(f"Unsupported assignment status: {status}")
        if not title or not title.strip():
            raise ValueError("Assignment title is required.")
        aid = str(uuid.uuid4())
        conn = self._conn()
        try:
            conn.execute(
                """INSERT INTO assignments
                   (assignment_id, course_id, title, description, requirements,
                    deadline, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    aid,
                    course_id,
                    title.strip(),
                    description.strip(),
                    requirements.strip(),
                    deadline,
                    status,
                    datetime.now().isoformat(),
                ),
            )
            conn.commit()
            return aid
        finally:
            conn.close()

    def get_assignment(self, assignment_id: str) -> Optional[Dict[str, Any]]:
        """Get an assignment by id."""
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM assignments WHERE assignment_id = ?",
                (assignment_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_assignments_for_course(self, course_id: str) -> List[Dict[str, Any]]:
        """List all assignments for a course."""
        conn = self._conn()
        try:
            rows = conn.execute(
                """SELECT * FROM assignments
                   WHERE course_id = ?
                   ORDER BY created_at DESC""",
                (course_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def update_assignment(
        self,
        assignment_id: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        requirements: Optional[str] = None,
        deadline: Optional[str] = None,
        status: Optional[str] = None,
    ) -> None:
        """Update an assignment's fields."""
        conn = self._conn()
        try:
            updates = []
            params: List[Any] = []
            if title is not None:
                updates.append("title = ?")
                params.append(title.strip())
            if description is not None:
                updates.append("description = ?")
                params.append(description.strip())
            if requirements is not None:
                updates.append("requirements = ?")
                params.append(requirements.strip())
            if deadline is not None:
                updates.append("deadline = ?")
                params.append(deadline)
            if status is not None:
                if status not in {"draft", "published", "closed", "archived"}:
                    raise ValueError(f"Unsupported assignment status: {status}")
                updates.append("status = ?")
                params.append(status)
            if not updates:
                return
            params.append(assignment_id)
            conn.execute(
                f"UPDATE assignments SET {', '.join(updates)} WHERE assignment_id = ?",
                params,
            )
            conn.commit()
        finally:
            conn.close()

    def delete_assignment(self, assignment_id: str) -> None:
        """Delete an assignment only when no student submissions depend on it."""
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            assignment = conn.execute(
                "SELECT 1 FROM assignments WHERE assignment_id = ?",
                (assignment_id,),
            ).fetchone()
            if not assignment:
                raise ValueError(f"Unknown assignment: {assignment_id}")
            submissions = conn.execute(
                "SELECT 1 FROM student_submissions WHERE assignment_id = ? LIMIT 1",
                (assignment_id,),
            ).fetchone()
            if submissions:
                raise ValueError(
                    "This assignment has submissions. Archive or close it instead of deleting it."
                )
            conn.execute(
                "DELETE FROM assessment_rubrics WHERE assignment_id = ?",
                (assignment_id,),
            )
            conn.execute(
                "DELETE FROM assignment_concept_links WHERE assignment_id = ?",
                (assignment_id,),
            )
            conn.execute(
                "DELETE FROM assignment_attachments WHERE assignment_id = ?",
                (assignment_id,),
            )
            conn.execute(
                "DELETE FROM assignments WHERE assignment_id = ?",
                (assignment_id,),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Submissions
    # ------------------------------------------------------------------
    def create_submission(
        self,
        assignment_id: str,
        student_id: str,
        filename: str,
        content: bytes,
    ) -> str:
        """Create a new student submission. Returns submission_id."""
        valid, message = validate_upload(filename, len(content))
        if not valid:
            raise ValueError(message)

        file_hash = hashlib.sha256(content).hexdigest()
        sid = str(uuid.uuid4())

        # Serialize duplicate checks so concurrent requests cannot create two
        # final submissions for the same student and assignment.
        conn = self._conn()
        stored_path = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT 1 FROM student_submissions WHERE assignment_id = ? AND student_id = ? LIMIT 1",
                (assignment_id, student_id),
            ).fetchone()
            if existing:
                raise ValueError("A final submission already exists for this assignment.")

            # Store file in a dedicated, assignment-scoped submissions directory.
        # The stored path is derived only from the service data dir, assignment
        # id, submission id and a sanitized filename - never from user input.
            submission_dir = self.data_dir / "submissions" / assignment_id
            submission_dir.mkdir(parents=True, exist_ok=True)
            safe_name = sanitize_filename(filename)
            stored_path = submission_dir / f"{sid}_{safe_name}"
            stored_path.write_bytes(content)
            conn.execute(
                """INSERT INTO student_submissions
                   (submission_id, assignment_id, student_id, filename, file_hash,
                    file_size, submitted_at, status, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    sid,
                    assignment_id,
                    student_id,
                    safe_name,
                    file_hash,
                    len(content),
                    datetime.now().isoformat(),
                    "submitted",
                    "{}",
                ),
            )
            conn.execute(
                """INSERT INTO submission_files
                   (file_id, submission_id, filename, stored_path, uploaded_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    str(uuid.uuid4()),
                    sid,
                    safe_name,
                    str(stored_path),
                    datetime.now().isoformat(),
                ),
            )
            conn.commit()
            return sid
        except Exception:
            conn.rollback()
            if stored_path and stored_path.exists():
                stored_path.unlink()
            raise
        finally:
            conn.close()

    def submit_assignment(
        self,
        assignment_id: str,
        student_id: str,
        filename: str,
        content: bytes,
    ) -> str:
        """Submit an assignment with full authorization and policy checks.

        Enforces:
          * student is enrolled in the assignment's course,
          * the assignment is published and available for submission,
          * the deadline (if set) has not passed.

        Raises ValueError with a clear message on any policy violation.
        """
        assignment = self.get_assignment(assignment_id)
        if not assignment:
            raise ValueError("Assignment not found.")

        if assignment.get("status") != "published":
            raise ValueError("This assignment is not published and cannot be submitted to.")

        if not self.student_can_access_assignment(student_id, assignment_id):
            raise ValueError("You are not enrolled in this assignment's course.")

        # Enforce deadline according to existing assignment policy.
        deadline = assignment.get("deadline")
        if deadline:
            try:
                deadline_dt = datetime.fromisoformat(deadline)
            except ValueError:
                deadline_dt = None
            if deadline_dt is not None and datetime.now() > deadline_dt:
                raise ValueError(
                    f"The submission deadline ({deadline[:10]}) has passed. "
                    "Late submissions are not accepted."
                )

        return self.create_submission(assignment_id, student_id, filename, content)

    def list_submissions_for_student_with_details(
        self, student_id: str
    ) -> List[Dict[str, Any]]:
        """List a student's submissions with assignment/course details and
        any instructor final grade. Each submission is a distinct record
        (history is preserved; submissions are never silently overwritten)."""
        conn = self._conn()
        try:
            rows = conn.execute(
                """SELECT ss.submission_id, ss.assignment_id, ss.student_id,
                          ss.filename, ss.file_hash, ss.file_size, ss.submitted_at,
                          ss.status, ss.metadata,
                          a.title as assignment_title, a.description as assignment_description,
                          a.requirements as assignment_requirements, a.deadline, a.status as assignment_status,
                          c.title as course_title, c.course_id as course_id,
                          ifg.final_score, ifg.final_letter_grade, ifg.written_feedback,
                          ifg.status as grade_status, ifg.reviewed_at
                     FROM student_submissions ss
                     JOIN assignments a ON ss.assignment_id = a.assignment_id
                     JOIN courses c ON a.course_id = c.course_id
                     LEFT JOIN instructor_final_grades ifg
                       ON ifg.submission_id = ss.submission_id AND ifg.status = 'approved'
                     WHERE ss.student_id = ?
                     ORDER BY ss.submitted_at DESC""",
                (student_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_submission(self, submission_id: str) -> Optional[Dict[str, Any]]:
        """Get a submission by id."""
        conn = self._conn()
        try:
            row = conn.execute(
                """SELECT ss.*, u.display_name AS student_name,
                          u.username AS student_username
                   FROM student_submissions ss
                   LEFT JOIN users u ON u.id = ss.student_id
                   WHERE ss.submission_id = ?""",
                (submission_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_submissions_for_assignment(self, assignment_id: str) -> List[Dict[str, Any]]:
        """List all submissions for an assignment."""
        conn = self._conn()
        try:
            rows = conn.execute(
                """SELECT ss.*, u.display_name as student_name, u.username as student_username
                   FROM student_submissions ss
                   JOIN users u ON ss.student_id = u.id
                   WHERE ss.assignment_id = ?
                   ORDER BY ss.submitted_at DESC""",
                (assignment_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def list_submissions_for_student(self, student_id: str) -> List[Dict[str, Any]]:
        """List all submissions for a student."""
        conn = self._conn()
        try:
            rows = conn.execute(
                """SELECT ss.*, a.title as assignment_title, c.title as course_title
                   FROM student_submissions ss
                   JOIN assignments a ON ss.assignment_id = a.assignment_id
                   JOIN courses c ON a.course_id = c.course_id
                   WHERE ss.student_id = ?
                   ORDER BY ss.submitted_at DESC""",
                (student_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def update_submission_status(
        self,
        submission_id: str,
        status: str,
    ) -> None:
        """Update submission status."""
        valid_statuses = {
            "draft", "published", "submitted", "under_review",
            "feedback_provided", "graded", "returned",
        }
        if status not in valid_statuses:
            raise ValueError(f"Invalid submission status: {status}")
        conn = self._conn()
        try:
            conn.execute(
                "UPDATE student_submissions SET status = ? WHERE submission_id = ?",
                (status, submission_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_submission_file(self, submission_id: str) -> Optional[Tuple[str, bytes]]:
        """Get the stored file for a submission. Returns (filename, content)."""
        conn = self._conn()
        try:
            row = conn.execute(
                """SELECT sf.filename, sf.stored_path
                   FROM submission_files sf
                   WHERE sf.submission_id = ?""",
                (submission_id,),
            ).fetchone()
            if not row:
                return None
            path = Path(row["stored_path"])
            if not path.exists():
                return None
            return row["filename"], path.read_bytes()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # AI Preliminary Assessments
    # ------------------------------------------------------------------
    def create_ai_preliminary_assessment(
        self,
        submission_id: str,
        ai_summary: str,
        ai_strengths: str,
        ai_weaknesses: str,
        ai_requirements_comparison: str,
        ai_improvements: str,
        ai_rubric_observations: str,
        ai_preliminary_score: Optional[int] = None,
    ) -> str:
        """Create an AI preliminary assessment for a submission."""
        aid = str(uuid.uuid4())
        conn = self._conn()
        try:
            # Check if an assessment already exists
            existing = conn.execute(
                "SELECT assessment_id FROM ai_preliminary_assessments WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            if existing:
                # Update existing
                conn.execute(
                    """UPDATE ai_preliminary_assessments
                       SET ai_summary = ?, ai_strengths = ?, ai_weaknesses = ?,
                           ai_requirements_comparison = ?, ai_improvements = ?,
                           ai_rubric_observations = ?, ai_preliminary_score = ?,
                           created_at = ?
                       WHERE submission_id = ?""",
                    (
                        ai_summary, ai_strengths, ai_weaknesses,
                        ai_requirements_comparison, ai_improvements,
                        ai_rubric_observations, ai_preliminary_score,
                        datetime.now().isoformat(),
                        submission_id,
                    ),
                )
                aid = existing["assessment_id"]
            else:
                conn.execute(
                    """INSERT INTO ai_preliminary_assessments
                       (assessment_id, submission_id, ai_summary, ai_strengths,
                        ai_weaknesses, ai_requirements_comparison, ai_improvements,
                        ai_rubric_observations, ai_preliminary_score, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        aid, submission_id, ai_summary, ai_strengths,
                        ai_weaknesses, ai_requirements_comparison, ai_improvements,
                        ai_rubric_observations, ai_preliminary_score,
                        datetime.now().isoformat(),
                    ),
                )
            conn.commit()
            return aid
        finally:
            conn.close()

    def get_ai_preliminary_assessment(
        self, submission_id: str
    ) -> Optional[Dict[str, Any]]:
        """Get the AI preliminary assessment for a submission."""
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM ai_preliminary_assessments WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Instructor Final Grades
    # ------------------------------------------------------------------
    def create_or_update_final_grade(
        self,
        submission_id: str,
        instructor_id: str,
        final_score: int,
        final_letter_grade: str,
        written_feedback: str,
        status: str = "approved",
    ) -> str:
        """Create or update an instructor's final grade for a submission."""
        if status not in {"draft", "returned", "approved"}:
            raise ValueError(f"Invalid grade status: {status}")
        gid = str(uuid.uuid4())
        conn = self._conn()
        try:
            submission = conn.execute(
                "SELECT assignment_id FROM student_submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            instructor = conn.execute(
                "SELECT role FROM users WHERE id = ?", (instructor_id,)
            ).fetchone()
            if not submission or not instructor:
                raise ValueError("Submission or instructor was not found.")
            if instructor["role"] != "teacher":
                raise PermissionError("Only the assigned teacher may grade submissions.")
            owner = conn.execute(
                """SELECT 1 FROM assignments a JOIN courses c ON c.course_id = a.course_id
                   WHERE a.assignment_id = ? AND c.owner_user_id = ?""",
                (submission["assignment_id"], instructor_id),
            ).fetchone()
            if not owner:
                raise PermissionError("Only the assigned teacher may grade submissions.")
            existing = conn.execute(
                "SELECT grade_id FROM instructor_final_grades WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            if existing:
                gid = existing["grade_id"]
                conn.execute(
                    """UPDATE instructor_final_grades
                       SET instructor_id = ?, final_score = ?, final_letter_grade = ?,
                           written_feedback = ?, status = ?, reviewed_at = ?
                       WHERE submission_id = ?""",
                    (
                        instructor_id, final_score, final_letter_grade,
                        written_feedback, status, datetime.now().isoformat(),
                        submission_id,
                    ),
                )
            else:
                conn.execute(
                    """INSERT INTO instructor_final_grades
                       (grade_id, submission_id, instructor_id, final_score,
                        final_letter_grade, written_feedback, status, reviewed_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        gid, submission_id, instructor_id, final_score,
                        final_letter_grade, written_feedback, status,
                        datetime.now().isoformat(),
                    ),
                )
            if status == "approved":
                conn.execute(
                    "UPDATE student_submissions SET status = 'graded' WHERE submission_id = ?",
                    (submission_id,),
                )
            conn.commit()
            return gid
        finally:
            conn.close()

    def get_final_grade(self, submission_id: str) -> Optional[Dict[str, Any]]:
        """Get the final grade for a submission."""
        conn = self._conn()
        try:
            row = conn.execute(
                """SELECT ifg.*, u.display_name as instructor_name
                   FROM instructor_final_grades ifg
                   JOIN users u ON ifg.instructor_id = u.id
                   WHERE ifg.submission_id = ?""",
                (submission_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Rubrics
    # ------------------------------------------------------------------
    def create_rubric_criterion(
        self,
        assignment_id: str,
        criterion: str,
        max_score: int,
        description: Optional[str] = None,
    ) -> str:
        """Create a rubric criterion for an assignment."""
        rid = str(uuid.uuid4())
        conn = self._conn()
        try:
            conn.execute(
                """INSERT INTO assessment_rubrics
                   (rubric_id, assignment_id, criterion, max_score, description)
                   VALUES (?, ?, ?, ?, ?)""",
                (rid, assignment_id, criterion, max_score, description or ""),
            )
            conn.commit()
            return rid
        finally:
            conn.close()

    def list_rubric_criteria(self, assignment_id: str) -> List[Dict[str, Any]]:
        """List rubric criteria for an assignment."""
        conn = self._conn()
        try:
            rows = conn.execute(
                """SELECT * FROM assessment_rubrics
                   WHERE assignment_id = ?
                   ORDER BY criterion""",
                (assignment_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Access control
    # ------------------------------------------------------------------
    def student_can_access_assignment(
        self, student_id: str, assignment_id: str
    ) -> bool:
        """Check if a student is enrolled in the course of an assignment."""
        conn = self._conn()
        try:
            row = conn.execute(
                """SELECT c.course_id FROM assignments a
                   JOIN courses c ON a.course_id = c.course_id
                   WHERE a.assignment_id = ?""",
                (assignment_id,),
            ).fetchone()
            if not row:
                return False
            course_id = row["course_id"]
            enrollment = conn.execute(
                "SELECT 1 FROM course_enrollments WHERE user_id = ? AND course_id = ?",
                (student_id, course_id),
            ).fetchone()
            return enrollment is not None
        finally:
            conn.close()

    def teacher_owns_assignment(
        self, teacher_id: str, assignment_id: str
    ) -> bool:
        """Check if a teacher owns the course of an assignment."""
        conn = self._conn()
        try:
            row = conn.execute(
                """SELECT c.owner_user_id FROM assignments a
                   JOIN courses c ON a.course_id = c.course_id
                   WHERE a.assignment_id = ?""",
                (assignment_id,),
            ).fetchone()
            if not row:
                return False
            return row["owner_user_id"] == teacher_id
        finally:
            conn.close()
