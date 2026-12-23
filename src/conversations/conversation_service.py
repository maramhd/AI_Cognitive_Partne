"""Conversation service for the AI Cognitive Partner V2.

Manages conversation lifecycle and messages. Keeps database access out of
UI pages by providing a clean service interface.

All operations use the same ``conversations`` and ``conversation_messages``
tables that were previously accessed directly from UI pages, preserving
backward compatibility with existing data.
"""

import datetime as _dt
import json
import logging
import uuid as _uuid
from typing import Any, Dict, List, Optional

from src.core.database import connect
from src.core.exceptions import (
    AuthorizationError,
    DatabaseError,
    NotFoundError,
    ValidationError,
)

logger = logging.getLogger(__name__)


class ConversationService:
    """Service for managing conversations and messages.

    Args:
        db_path: Path to the SQLite database containing the
            ``conversations`` and ``conversation_messages`` tables.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path

    # ------------------------------------------------------------------
    # Conversation CRUD
    # ------------------------------------------------------------------

    def create_conversation(
        self,
        student_id: str,
        course_id: str,
        title: str,
        role: str = "student",
        selected_source_ids: Optional[List[str]] = None,
    ) -> str:
        """Create a new conversation.

        Args:
            student_id: ID of the student who owns the conversation.
            course_id: ID of the course the conversation belongs to.
            title: Human-readable conversation title.
            role: Role of the user creating the conversation.
            selected_source_ids: Optional list of selected source IDs.

        Returns:
            The new conversation ID.

        Raises:
            AuthorizationError: If a student is not enrolled in the course.
            ValidationError: If required fields are missing.
        """
        if not student_id or not course_id or not title:
            raise ValidationError(
                "student_id, course_id, and title are required.",
                code="missing_fields",
            )

        if role == "student":
            self._verify_enrollment(student_id, course_id)

        conversation_id = str(_uuid.uuid4())
        now = _dt.datetime.now().isoformat()
        source_ids_json = json.dumps(selected_source_ids or [])

        try:
            with connect(self.db_path) as conn:
                conn.execute(
                    """INSERT INTO conversations
                       (conversation_id, student_id, course_id, title,
                        created_at, updated_at, selected_source_ids)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        conversation_id,
                        student_id,
                        course_id,
                        title.strip(),
                        now,
                        now,
                        source_ids_json,
                    ),
                )
            logger.info(
                "Created conversation %s for student %s in course %s",
                conversation_id, student_id, course_id,
            )
            return conversation_id
        except AuthorizationError:
            raise
        except Exception as exc:
            logger.error("Error creating conversation: %s", exc)
            raise DatabaseError(
                "Could not create conversation.",
                code="conversation_create_failed",
            ) from exc

    def get_conversation(
        self,
        conversation_id: str,
        student_id: str,
        course_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Return a conversation if it belongs to the given student/course.

        Returns ``None`` if not found or not accessible.
        """
        try:
            with connect(self.db_path) as conn:
                row = conn.execute(
                    """SELECT * FROM conversations
                       WHERE conversation_id = ?
                         AND student_id = ?
                         AND course_id = ?""",
                    (conversation_id, student_id, course_id),
                ).fetchone()
                return dict(row) if row else None
        except Exception as exc:
            logger.error("Error retrieving conversation %s: %s", conversation_id, exc)
            raise DatabaseError(
                "Could not retrieve conversation.",
                code="conversation_get_failed",
            ) from exc

    def conversation_belongs_to(
        self,
        conversation_id: str,
        student_id: str,
        course_id: str,
    ) -> bool:
        """Return True if the conversation belongs to the given student/course."""
        try:
            with connect(self.db_path) as conn:
                row = conn.execute(
                    """SELECT 1 FROM conversations
                       WHERE conversation_id = ?
                         AND student_id = ?
                         AND course_id = ?""",
                    (conversation_id, student_id, course_id),
                ).fetchone()
                return row is not None
        except Exception as exc:
            logger.error(
                "Error checking conversation ownership %s: %s",
                conversation_id, exc,
            )
            return False

    def list_conversations(
        self,
        student_id: str,
        course_id: str,
    ) -> List[Dict[str, Any]]:
        """List conversations for a student in a course, newest first."""
        try:
            with connect(self.db_path) as conn:
                rows = conn.execute(
                    """SELECT conversation_id, title, created_at, updated_at,
                              selected_source_ids
                       FROM conversations
                       WHERE student_id = ? AND course_id = ?
                       ORDER BY updated_at DESC""",
                    (student_id, course_id),
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error(
                "Error listing conversations for student %s: %s",
                student_id, exc,
            )
            raise DatabaseError(
                "Could not list conversations.",
                code="conversation_list_failed",
            ) from exc

    def update_conversation_title(
        self,
        conversation_id: str,
        student_id: str,
        course_id: str,
        title: str,
    ) -> bool:
        """Update a conversation title if it belongs to the student/course."""
        if not title or not title.strip():
            raise ValidationError(
                "Title cannot be empty.",
                code="invalid_title",
            )
        if not self.conversation_belongs_to(conversation_id, student_id, course_id):
            raise AuthorizationError(
                "Conversation not found or not accessible.",
                code="conversation_not_found",
            )
        try:
            with connect(self.db_path) as conn:
                cursor = conn.execute(
                    """UPDATE conversations
                       SET title = ?, updated_at = ?
                       WHERE conversation_id = ? AND student_id = ? AND course_id = ?""",
                    (
                        title.strip(),
                        _dt.datetime.now().isoformat(),
                        conversation_id,
                        student_id,
                        course_id,
                    ),
                )
                return cursor.rowcount == 1
        except AuthorizationError:
            raise
        except Exception as exc:
            logger.error("Error updating conversation %s: %s", conversation_id, exc)
            raise DatabaseError(
                "Could not update conversation.",
                code="conversation_update_failed",
            ) from exc

    def update_conversation_sources(
        self,
        conversation_id: str,
        student_id: str,
        course_id: str,
        selected_source_ids: List[str],
    ) -> bool:
        """Persist the source selection scoped to one conversation.

        The workspace calls this whenever the user changes which sources are
        checked, and restores the selection when the conversation is reopened
        so each conversation keeps discussing the same sources.
        """
        if not self.conversation_belongs_to(conversation_id, student_id, course_id):
            raise AuthorizationError(
                "Conversation not found or not accessible.",
                code="conversation_not_found",
            )
        try:
            payload = json.dumps([str(s) for s in (selected_source_ids or [])])
            with connect(self.db_path) as conn:
                cursor = conn.execute(
                    """UPDATE conversations
                       SET selected_source_ids = ?, updated_at = ?
                       WHERE conversation_id = ? AND student_id = ? AND course_id = ?""",
                    (
                        payload,
                        _dt.datetime.now().isoformat(),
                        conversation_id,
                        student_id,
                        course_id,
                    ),
                )
                return cursor.rowcount == 1
        except AuthorizationError:
            raise
        except Exception as exc:
            logger.error(
                "Error updating sources for conversation %s: %s", conversation_id, exc
            )
            raise DatabaseError(
                "Could not update conversation sources.",
                code="conversation_sources_update_failed",
            ) from exc

    def delete_conversation(
        self,
        conversation_id: str,
        student_id: str,
        course_id: str,
    ) -> bool:
        """Delete a conversation and its messages if owned by the student."""
        if not self.conversation_belongs_to(conversation_id, student_id, course_id):
            raise AuthorizationError(
                "Conversation not found or not accessible.",
                code="conversation_not_found",
            )
        try:
            with connect(self.db_path) as conn:
                conn.execute(
                    "DELETE FROM conversation_messages WHERE conversation_id = ?",
                    (conversation_id,),
                )
                cursor = conn.execute(
                    "DELETE FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                )
                return cursor.rowcount == 1
        except AuthorizationError:
            raise
        except Exception as exc:
            logger.error("Error deleting conversation %s: %s", conversation_id, exc)
            raise DatabaseError(
                "Could not delete conversation.",
                code="conversation_delete_failed",
            ) from exc

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    def save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources_used: Optional[List[Dict[str, Any]]] = None,
        student_id: Optional[str] = None,
        course_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Save a message to a conversation.

        Args:
            conversation_id: ID of the conversation.
            role: Message role ('user' or 'assistant').
            content: Message text content.
            sources_used: Optional list of source dicts (JSON serialized).
            student_id: Required for authorization check.
            course_id: Required for authorization check.
            metadata: Optional metadata dict (JSON serialized).

        Returns:
            The new message ID.

        Raises:
            AuthorizationError: If the conversation is not accessible.
            ValidationError: If role or content is invalid.
        """
        if role not in {"user", "assistant"}:
            raise ValidationError(
                f"Invalid message role: {role}",
                code="invalid_role",
            )
        if not content or not content.strip():
            raise ValidationError(
                "Message content cannot be empty.",
                code="empty_content",
            )

        if student_id is not None and course_id is not None:
            if not self.conversation_belongs_to(conversation_id, student_id, course_id):
                raise AuthorizationError(
                    "Conversation access is not authorized.",
                    code="conversation_not_authorized",
                )

        message_id = str(_uuid.uuid4())
        now = _dt.datetime.now().isoformat()
        sources_json = json.dumps(sources_used or [])
        metadata_json = json.dumps(metadata) if metadata else None

        try:
            with connect(self.db_path) as conn:
                # Verify ownership within the transaction
                owner = conn.execute(
                    """SELECT 1 FROM conversations
                       WHERE conversation_id = ?""",
                    (conversation_id,),
                ).fetchone()
                if not owner:
                    raise NotFoundError(
                        "Conversation not found.",
                        code="conversation_not_found",
                    )

                conn.execute(
                    """INSERT INTO conversation_messages
                       (message_id, conversation_id, role, content, timestamp,
                        sources_used, metadata)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        message_id,
                        conversation_id,
                        role,
                        content.strip(),
                        now,
                        sources_json,
                        metadata_json,
                    ),
                )
                conn.execute(
                    """UPDATE conversations SET updated_at = ?
                       WHERE conversation_id = ?""",
                    (now, conversation_id),
                )
            logger.info(
                "Saved %s message to conversation %s",
                role, conversation_id,
            )
            return message_id
        except (AuthorizationError, NotFoundError):
            raise
        except Exception as exc:
            logger.error("Error saving message to conversation %s: %s", conversation_id, exc)
            raise DatabaseError(
                "Could not save message.",
                code="message_save_failed",
            ) from exc

    def get_messages(
        self,
        conversation_id: str,
        student_id: str,
        course_id: str,
    ) -> List[Dict[str, Any]]:
        """Return all messages for a conversation, oldest first."""
        if not self.conversation_belongs_to(conversation_id, student_id, course_id):
            return []
        try:
            with connect(self.db_path) as conn:
                rows = conn.execute(
                    """SELECT role, content, timestamp, sources_used, metadata
                       FROM conversation_messages
                       WHERE conversation_id = ?
                       ORDER BY timestamp ASC""",
                    (conversation_id,),
                ).fetchall()
                results = []
                for row in rows:
                    results.append({
                        "role": row["role"],
                        "content": row["content"],
                        "timestamp": row["timestamp"],
                        "sources_used": (
                            json.loads(row["sources_used"])
                            if row["sources_used"] else []
                        ),
                        "metadata": (
                            json.loads(row["metadata"])
                            if row["metadata"] else None
                        ),
                    })
                return results
        except Exception as exc:
            logger.error(
                "Error getting messages for conversation %s: %s",
                conversation_id, exc,
            )
            raise DatabaseError(
                "Could not retrieve messages.",
                code="message_get_failed",
            ) from exc

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _verify_enrollment(self, student_id: str, course_id: str) -> None:
        """Verify that a student is enrolled in a course.

        Raises AuthorizationError if not enrolled.
        """
        from src.security.user_manager import has_course_access

        if not has_course_access(self.db_path, student_id, course_id):
            raise AuthorizationError(
                "The student is not enrolled in this course.",
                code="not_enrolled",
            )
