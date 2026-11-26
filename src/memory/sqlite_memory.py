"""
Local SQLite memory backend for NotebookLM Clone.

Replaces Zep Cloud dependency with a local SQLite database.
Provides persistent conversation memory with user/session isolation.
"""

import logging
import sqlite3
import os
import uuid
import json
from typing import Optional, Any, Dict, List
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SQLiteMemoryBackend:
    """
    Local SQLite-based conversation memory.

    Supports:
    - User IDs and session IDs
    - User messages and assistant responses
    - Timestamps and conversation history
    - Conversation context retrieval
    - Session summaries
    - User preferences
    - Document metadata
    - Source document references
    - Session clearing
    - User/session isolation

    Database path is configurable, defaulting to
    ./data/local_memory.db relative to the project root.
    """

    def __init__(self, db_path: str = None):
        if db_path is None:
            # Default to data/local_memory.db relative to project root
            project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            db_path = os.path.join(project_dir, "data", "local_memory.db")

        self.db_path = db_path
        self._ensure_dir()
        self._create_tables()
        # Try to retrieve stored session ID for persistence across restarts
        self._stored_session_id = self._get_stored_session_id()
        logger.info(f"SQLiteMemoryBackend initialized at {self.db_path}, stored session: {self._stored_session_id}")

    def _get_stored_session_id(self, user_id: str = "streamlit_user") -> Optional[str]:
        """
        Retrieve the stored session ID for a specific user if it exists.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT value FROM user_preferences WHERE key = 'session_id' AND user_id = ?",
                (user_id,),
            )
            row = cursor.fetchone()
            if row:
                return row[0]
        except Exception as e:
            logger.warning(f"Could not retrieve stored session ID: {e}")
        return None

    def store_session_id(self, session_id: str, user_id: str = "streamlit_user"):
        """
        Store the session ID for a specific user.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            # Check if already exists
            cursor.execute(
                "SELECT id FROM user_preferences WHERE key = 'session_id' AND user_id = ?",
                (user_id,),
            )
            existing = cursor.fetchone()
            if existing:
                cursor.execute(
                    "UPDATE user_preferences SET value = ?, session_id = ? WHERE key = 'session_id' AND user_id = ?",
                    (session_id, session_id, user_id),
                )
            else:
                cursor.execute(
                    """INSERT INTO user_preferences (user_id, session_id, key, value, timestamp)
                       VALUES (?, ?, 'session_id', ?, ?)""",
                    (user_id, session_id, session_id, datetime.now().isoformat()),
                )

            conn.commit()
        except Exception as e:
            logger.warning(f"Could not store session ID: {e}")
    def _ensure_dir(self):
        """Ensure the database directory exists."""
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)

    def _get_connection(self):
        """Get a new database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _create_tables(self):
        """Create all necessary tables if they don't exist."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            # Conversation turns table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    sources_used TEXT,  -- JSON string
                    metadata TEXT  -- JSON string
                )
            """)

            # User preferences table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_preferences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)

            # Document metadata table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS document_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT,
                    chunk_count INTEGER,
                    uploaded_at TEXT NOT NULL,
                    metadata TEXT  -- JSON string
                )
            """)

            # Session summaries table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS session_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    summary_text TEXT,
                    created_at TEXT NOT NULL
                )
            """)

            # Create indexes for performance
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conv_turns_session ON conversation_turns(session_id, role, timestamp)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_conv_turns_user_session ON conversation_turns(user_id, session_id, timestamp)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_prefs_user_session ON user_preferences(user_id, session_id, key)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_docs_user_session ON document_metadata(user_id, session_id, filename)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_summaries_user_session ON session_summaries(user_id, session_id)"
            )

            # Additive migration for course context.
            for table in ("conversation_turns", "document_metadata"):
                cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
                if "course_id" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN course_id TEXT")
            conn.execute("UPDATE conversation_turns SET course_id = 'legacy-default' WHERE course_id IS NULL")
            conn.execute("UPDATE document_metadata SET course_id = 'legacy-default' WHERE course_id IS NULL")
            # Additive: persistent student accounts and enrollments.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    display_name TEXT,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS course_enrollments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    course_id TEXT NOT NULL,
                    enrolled_at TEXT NOT NULL,
                    UNIQUE(user_id, course_id)
                )
            """)
            conn.commit()
            logger.info("SQLite memory tables created successfully")
        finally:
            conn.close()

    # --- Conversation Turn Methods ---

    def save_conversation_turn(
        self,
        user_query: str,
        assistant_response: str,
        sources_used: List[Dict[str, Any]] = None,
        user_id: str = "streamlit_user",
        session_id: str = None,
        metadata: Dict[str, Any] = None,
    ):
        """
        Save a conversation turn (user query + assistant response) to the database.

        IMPORTANT: If assistant_response is empty/None, only the user message
        is saved. Empty assistant responses are never stored as successful answers.
        """
        if session_id is None:
            session_id = str(uuid.uuid4()) if False else "default_session"

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            timestamp = datetime.now().isoformat()

            # Serialize sources_used as JSON
            sources_json = ""
            if sources_used is not None:
                import json
                sources_json = str(sources_used)

            # Insert user message (only if non-empty)
            if user_query and user_query.strip():
                cursor.execute(
                    """INSERT INTO conversation_turns 
                       (user_id, session_id, role, content, timestamp, sources_used, metadata) 
                       VALUES (?, ?, 'user', ?, ?, ?, ?)""",
                    (user_id, session_id, user_query, timestamp, sources_json, str(metadata) if metadata else None),
                )

            # Insert assistant response (only if non-empty)
            if assistant_response and assistant_response.strip():
                cursor.execute(
                    """INSERT INTO conversation_turns 
                       (user_id, session_id, role, content, timestamp, sources_used, metadata) 
                       VALUES (?, ?, 'assistant', ?, ?, ?, ?)""",
                    (user_id, session_id, assistant_response, timestamp, sources_json, str(metadata) if metadata else None),
                )

            conn.commit()
            logger.info(f"Saved conversation turn for session {session_id}")
        finally:
            conn.close()

    def get_conversation_history(
        self,
        user_id: str = "streamlit_user",
        session_id: str = None,
        limit: int = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve conversation history for a user/session.

        Returns a list of dicts with 'role', 'content', 'timestamp', 'sources_used'.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            query = """
                SELECT role, content, timestamp, sources_used 
                FROM conversation_turns 
                WHERE user_id = ? AND session_id = ?
                ORDER BY timestamp ASC
            """
            params = [user_id, session_id] if session_id else [user_id]

            if limit:
                query += " LIMIT ?"
                params.append(limit)

            cursor.execute(query, params)
            rows = cursor.fetchall()

            history = []
            for row in rows:
                history.append({
                    "role": row["role"],
                    "content": row["content"],
                    "timestamp": row["timestamp"],
                    "sources_used": row["sources_used"],
                })

            return history
        finally:
            conn.close()

    # --- User Preferences Methods ---

    def save_user_preferences(self, preferences: Dict[str, Any], user_id: str = "streamlit_user", session_id: str = None):
        """
        Save user preferences to the database.
        """
        if session_id is None:
            session_id = str(uuid.uuid4()) if False else "default_session"

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            timestamp = datetime.now().isoformat()

            for key, value in preferences.items():
                cursor.execute(
                    """INSERT INTO user_preferences (user_id, session_id, key, value, timestamp)
                       VALUES (?, ?, ?, ?, ?)""",
                    (user_id, session_id, key, str(value), timestamp),
                )

            conn.commit()
            logger.info(f"Saved user preferences for session {session_id}")
        finally:
            conn.close()

    def get_user_preferences(self, keys: List[str] = None, user_id: str = "streamlit_user", session_id: str = None) -> Dict[str, Any]:
        """
        Retrieve user preferences from the database.

        Args:
            keys: List of preference keys to retrieve. If None, retrieve all.
            user_id: User identifier.
            session_id: Session identifier.

        Returns:
            Dict of preference key-value pairs.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            query = """
                SELECT key, value FROM user_preferences 
                WHERE user_id = ? AND session_id = ?
            """
            params = [user_id, session_id] if session_id else [user_id]

            if keys:
                placeholders = ", ".join(["?" for _ in keys])
                query += f" AND key IN ({placeholders})"
                params.extend(keys)

            cursor.execute(query, params)
            rows = cursor.fetchall()

            prefs = {}
            for row in rows:
                prefs[row["key"]] = row["value"]

            return prefs
        finally:
            conn.close()

    # --- Document Metadata Methods ---

    def save_document_metadata(self, filename: str, file_type: str, chunk_count: int,
                               metadata: Dict[str, Any] = None,
                               user_id: str = "streamlit_user", session_id: str = None,
                               course_id: str = None):
        """
        Save document metadata to the database.
        """
        if session_id is None:
            session_id = str(uuid.uuid4()) if False else "default_session"

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            timestamp = datetime.now().isoformat()

            meta_json = ""
            if metadata is not None:
                import json
                meta_json = str(metadata)

            if course_id is None:
                course_id = "legacy-default"
            cursor.execute(
                """INSERT INTO document_metadata 
                   (user_id, session_id, filename, file_type, chunk_count, uploaded_at, metadata, course_id) 
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, session_id, filename, file_type, chunk_count, timestamp, meta_json, course_id),
            )

            conn.commit()
            logger.info(f"Saved document metadata: {filename} for session {session_id}")
        finally:
            conn.close()

    def get_document_metadata(self, filename: str = None, user_id: str = "streamlit_user", session_id: str = None) -> List[Dict[str, Any]]:
        """
        Retrieve document metadata from the database.

        Args:
            filename: Specific filename to retrieve. If None, retrieve all.
            user_id: User identifier.
            session_id: Session identifier.

        Returns:
            List of dicts with document metadata.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            query = """
                SELECT filename, file_type, chunk_count, uploaded_at, metadata 
                FROM document_metadata 
                WHERE user_id = ? AND session_id = ?
            """
            params = [user_id, session_id] if session_id else [user_id]

            if filename:
                query += " AND filename = ?"
                params.append(filename)

            cursor.execute(query, params)
            rows = cursor.fetchall()

            results = []
            for row in rows:
                results.append({
                    "filename": row["filename"],
                    "file_type": row["file_type"],
                    "chunk_count": row["chunk_count"],
                    "uploaded_at": row["uploaded_at"],
                    "metadata": row["metadata"],
                })

            return results
        finally:
            conn.close()

    def delete_document_metadata(self, filename: str, user_id: str = "streamlit_user",
                                session_id: str = None):
        """Delete document metadata rows for a given file."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            if session_id is None:
                cursor.execute(
                    "DELETE FROM document_metadata WHERE user_id = ? AND filename = ?",
                    (user_id, filename),
                )
            else:
                cursor.execute(
                    "DELETE FROM document_metadata WHERE user_id = ? AND session_id = ? AND filename = ?",
                    (user_id, session_id, filename),
                )
            conn.commit()
        finally:
            conn.close()

    # --- Session Summary Methods ---

    def get_session_summary(self, user_id: str = "streamlit_user", session_id: str = None) -> Dict[str, Any]:
        """
        Get a summary of the conversation session.

        Returns dict with message counts, timestamps, etc.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            base_query = """
                SELECT role, COUNT(*) as cnt 
                FROM conversation_turns 
                WHERE user_id = ? AND session_id = ?
                GROUP BY role
            """
            params = [user_id, session_id] if session_id else [user_id]

            cursor.execute(base_query, params)
            rows = cursor.fetchall()

            user_messages = 0
            assistant_messages = 0

            for row in rows:
                if row["role"] == "user":
                    user_messages = row["cnt"]
                elif row["role"] == "assistant":
                    assistant_messages = row["cnt"]

            # Get last interaction timestamp
            last_query = """
                SELECT MAX(timestamp) as last_ts 
                FROM conversation_turns 
                WHERE user_id = ? AND session_id = ?
            """
            cursor.execute(last_query, params)
            last_row = cursor.fetchone()
            last_interaction = last_row["last_ts"] if last_row else None

            total_messages = user_messages + assistant_messages

            summary = {
                "session_id": session_id,
                "user_id": user_id,
                "total_messages": total_messages,
                "user_messages": user_messages,
                "assistant_messages": assistant_messages,
                "context_available": total_messages > 0,
                "last_interaction": last_interaction,
            }

            return summary
        finally:
            conn.close()

    # --- Session Clearing Methods ---

    def clear_session(self, user_id: str = "streamlit_user", session_id: str = None):
        """
        Clear all conversation data for a session.

        Creates a new session ID if none provided, or clears all data for the given session.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            if session_id:
                cursor.execute(
                    "DELETE FROM conversation_turns WHERE user_id = ? AND session_id = ?",
                    (user_id, session_id),
                )
                cursor.execute(
                    "DELETE FROM user_preferences WHERE user_id = ? AND session_id = ?",
                    (user_id, session_id),
                )
                cursor.execute(
                    "DELETE FROM document_metadata WHERE user_id = ? AND session_id = ?",
                    (user_id, session_id),
                )
                cursor.execute(
                    "DELETE FROM session_summaries WHERE user_id = ? AND session_id = ?",
                    (user_id, session_id),
                )
                logger.info(f"Cleared session {session_id}")
            else:
                # Clear all data (use with caution)
                cursor.execute("DELETE FROM conversation_turns")
                cursor.execute("DELETE FROM user_preferences")
                cursor.execute("DELETE FROM document_metadata")
                cursor.execute("DELETE FROM session_summaries")
                logger.info("Cleared all conversation data")

            conn.commit()
        finally:
            conn.close()

    # --- Relevant Memory Retrieval Methods ---

    def get_relevant_memory(self, query: str, user_id: str = "streamlit_user", session_id: str = None, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memory entries based on a query string.

        Uses LIKE matching on content for semantic approximation.
        In a production system, this would use embeddings + vector search,
        but for local SQLite we use text matching.
        """
        results = []
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            search_term = f"%{query}%"

            if session_id:
                cursor.execute(
                    """SELECT role, content, timestamp FROM conversation_turns 
                       WHERE user_id = ? AND session_id = ? AND content LIKE ?
                       ORDER BY timestamp DESC LIMIT ?""",
                    (user_id, session_id, search_term, limit),
                )
            else:
                cursor.execute(
                    """SELECT role, content, timestamp FROM conversation_turns 
                       WHERE user_id = ? AND content LIKE ?
                       ORDER BY timestamp DESC LIMIT ?""",
                    (user_id, search_term, limit),
                )

            rows = cursor.fetchall()
            for row in rows:
                results.append({
                    "content": row["content"],
                    "role": row["role"],
                    "timestamp": row["timestamp"],
                })
        finally:
            conn.close()

        return results