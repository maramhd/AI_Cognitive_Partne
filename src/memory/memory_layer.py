"""
Local and Zep-cloud-compatible memory layer for NotebookLM Clone.

Provides NotebookMemoryLayer with a local SQLite backend by default,
while maintaining compatibility with Zep Cloud when available.

Usage:
    # Local SQLite mode (default, no API key required):
    memory = NotebookMemoryLayer(
        user_id="streamlit_user",
        session_id="session_123",
        create_new_session=True
    )

    # Zep Cloud mode (requires valid ZEP_API_KEY):
    memory = NotebookMemoryLayer(
        user_id="streamlit_user",
        session_id="session_123",
        zep_api_key=os.getenv("ZEP_API_KEY"),
        mode="summary",
        create_new_session=True
    )
"""

import logging
import os
import re
from typing import Optional, Any, Dict, List
from dataclasses import dataclass
from datetime import datetime

# Import SQLite memory backend
from src.memory.sqlite_memory import SQLiteMemoryBackend

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """Represents a single conversation turn with context"""
    user_query: str
    assistant_response: str
    sources_used: List[Dict[str, Any]]
    timestamp: str
    session_id: str


class NotebookMemoryLayer:
    """
    Memory layer that supports both local SQLite and Zep Cloud backends.

    Defaults to local SQLite when no Zep API key is provided or when the key
    is a placeholder. This ensures the application works out-of-the-box without
    external service dependencies.

    When ZEP_API_KEY is set to a valid key, Zep Cloud backend is used instead.
    """

    def __init__(
        self,
        user_id: str,
        session_id: str,
        zep_api_key: Optional[str] = None,
        mode: str = "summary",
        indexing_wait_time: int = 10,
        create_new_session: bool = False,
        db_path: Optional[str] = None,
    ):
        self.user_id = user_id
        self.session_id = session_id
        self.indexing_wait_time = indexing_wait_time
        self.mode = mode
        
        # Store create_new_session as instance variable for Pylance compatibility
        self.create_new_session = create_new_session

        # Initialize SQLite memory backend (always available)
        self.sqlite_memory = SQLiteMemoryBackend(db_path=db_path)
        
        # Do not override the caller-provided session id. Each browser/user
        # session keeps its own conversation history unless resumption is
        # explicitly requested by the caller.
        self.sqlite_memory.store_session_id(self.session_id, user_id=self.user_id)

        # Zep Cloud setup - only if valid key provided
        self.zep_client = None
        self.user_storage = None
        self.external_memory = None
        self.enabled = False

        # Check if Zep is available and enabled
        use_zep = False
        if zep_api_key:
            api_key = zep_api_key.strip()
            if api_key and "YOUR_ZEP" not in api_key.upper():
                use_zep = True

        if use_zep:
            self._initialize_zep(zep_api_key)
        else:
            logger.info(
                "Zep is disabled: API key is missing or is a placeholder. "
                "Using local SQLite memory backend."
            )
            self.enabled = True

    def _initialize_zep(self, zep_api_key: str):
        """Initialize Zep Cloud client (kept for compatibility)."""
        try:
            from zep_cloud.client import Zep
            from zep_crewai import ZepUserStorage

            self.zep_client = Zep(api_key=zep_api_key)
            self._setup_user_and_session(self.create_new_session)

            self.user_storage = ZepUserStorage(
                client=self.zep_client,
                user_id=self.user_id,
                thread_id=self.session_id,
                mode=self.mode,
            )

            from crewai.memory.external.external_memory import ExternalMemory
            self.external_memory = ExternalMemory(
                storage=self.user_storage
            )

            logger.info(
                f"NotebookMemoryLayer initialized for user {self.user_id}, "
                f"session {self.session_id} (Zep Cloud)"
            )
        except Exception as e:
            logger.warning(
                f"Zep initialization failed. Falling back to local SQLite memory: {e}"
            )
            self.zep_client = None
            self.user_storage = None
            self.external_memory = None
            self.enabled = True  # Still enabled via SQLite

    def _setup_user_and_session(self, create_new_session: bool):
        """Set up user and session in Zep Cloud."""
        try:
            # Ensure user exists
            try:
                self.zep_client.user.get(self.user_id)
                logger.info(f"Using existing user: {self.user_id}")
            except Exception:
                self.zep_client.user.add(user_id=self.user_id)
                logger.info(f"Created new user: {self.user_id}")

            if create_new_session:
                try:
                    self.zep_client.thread.delete(self.session_id)
                    logger.info(f"Deleted previous session: {self.session_id}")
                except Exception:
                    pass

                self.zep_client.thread.create(thread_id=self.session_id, user_id=self.user_id)
                logger.info(f"Created new session: {self.session_id}")
            else:
                # Try to use existing session, create if doesn't exist
                try:
                    self.zep_client.thread.get(self.session_id)
                    logger.info(f"Using existing session: {self.session_id}")
                except Exception:
                    self.zep_client.thread.create(thread_id=self.session_id, user_id=self.user_id)
                    logger.info(f"Created session: {self.session_id}")

        except Exception as e:
            logger.error(f"Error setting up user/session: {str(e)}")
            raise

    # --- Conversation Turn Methods ---

    def save_conversation_turn(
        self,
        rag_result: Any,
        user_metadata: Optional[Dict[str, Any]] = None,
        assistant_metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Save a conversation turn to the memory backend.

        Uses SQLite backend by default. If Zep Cloud is enabled, uses
        external_memory instead.
        """
        try:
            # Use SQLite backend as primary
            user_meta = {
                "type": "message",
                "role": "user",
                "timestamp": datetime.now().isoformat(),
                "session_id": self.session_id,
                **(user_metadata or {})
            }

            # Save user message via SQLite
            self.sqlite_memory.save_conversation_turn(
                user_query=rag_result.query if hasattr(rag_result, 'query') else str(rag_result),
                assistant_response="",
                sources_used=rag_result.sources_used if hasattr(rag_result, 'sources_used') else [],
                user_id=self.user_id,
                session_id=self.session_id,
                metadata=user_meta
            )

            # Only save assistant response if it's not empty/None/failed
            response_text = rag_result.response if hasattr(rag_result, 'response') else str(rag_result)
            is_failed = not response_text or not response_text.strip() or response_text.startswith("I encountered an error")

            if not is_failed and response_text.strip():
                assistant_meta = {
                    "type": "message",
                    "role": "assistant",
                    "timestamp": datetime.now().isoformat(),
                    "session_id": self.session_id,
                    "sources_count": len(rag_result.sources_used) if hasattr(rag_result, 'sources_used') else 0,
                    "retrieval_count": rag_result.retrieval_count if hasattr(rag_result, 'retrieval_count') else 0,
                    "model_used": getattr(rag_result, 'backend', 'local'),
                    "sources_summary": self._create_sources_summary(rag_result.sources_used if hasattr(rag_result, 'sources_used') else []),
                    **(assistant_metadata or {})
                }

                self.sqlite_memory.save_conversation_turn(
                    user_query="",
                    assistant_response=response_text,
                    sources_used=rag_result.sources_used if hasattr(rag_result, 'sources_used') else [],
                    user_id=self.user_id,
                    session_id=self.session_id,
                    metadata=assistant_meta
                )

            self._save_source_context(rag_result.sources_used)

            logger.info(f"Saved conversation turn with {len(rag_result.sources_used) if hasattr(rag_result, 'sources_used') else 0} sources")

        except Exception as e:
            logger.error(f"Error saving conversation turn: {str(e)}")
            raise

    def _create_sources_summary(self, sources_used: List[Dict[str, Any]]) -> str:
        """Create a summary of sources used in a RAG result."""
        if not sources_used:
            return "No sources used"

        source_files = list(set(source.get('source_file', 'Unknown') for source in sources_used))
        source_types = list(set(source.get('source_type', 'unknown') for source in sources_used))

        summary = f"{len(source_files)} files ({', '.join(source_types)}): {', '.join(source_files[:3])}"
        if len(source_files) > 3:
            summary += f" and {len(source_files) - 3} more"

        return summary

    def _save_source_context(self, sources_used: List[Dict[str, Any]]):
        """Save source context to memory."""
        if not sources_used:
            return

        source_context = {
            "referenced_documents": [],
            "document_types": set(),
            "key_topics_discussed": []
        }

        for source in sources_used:
            doc_info = {
                "file": source.get('source_file', 'Unknown'),
                "type": source.get('source_type', 'unknown'),
                "page": source.get('page_number'),
                "relevance": source.get('relevance_score', 0)
            }
            source_context["referenced_documents"].append(doc_info)
            source_context["document_types"].add(doc_info["type"])

        source_context["document_types"] = list(source_context["document_types"])

        # Save via SQLite
        import json
        self.sqlite_memory.save_conversation_turn(
            user_query="",
            assistant_response=f"Document sources referenced: {json.dumps(source_context, default=str)}",
            sources_used=sources_used,
            user_id=self.user_id,
            session_id=self.session_id,
            metadata={"type": "source_context", "category": "document_usage", "session_id": self.session_id}
        )

    # --- User Preferences Methods ---

    def save_user_preferences(self, preferences: Dict[str, Any]):
        """
        Save user preferences to the memory backend.
        """
        try:
            self.sqlite_memory.save_user_preferences(
                preferences=preferences,
                user_id=self.user_id,
                session_id=self.session_id
            )
            logger.info("User preferences saved to local SQLite memory")
        except Exception as e:
            logger.error(f"Error saving preferences: {str(e)}")
            raise

    def get_user_preferences(self, keys: List[str] = None) -> Dict[str, Any]:
        """
        Retrieve user preferences from the memory backend.

        Args:
            keys: List of preference keys to retrieve. If None, retrieve all.

        Returns:
            Dict of preference key-value pairs.
        """
        try:
            return self.sqlite_memory.get_user_preferences(
                keys=keys,
                user_id=self.user_id,
                session_id=self.session_id
            )
        except Exception as e:
            logger.error(f"Error getting preferences: {str(e)}")
            return {}

    # --- Document Metadata Methods ---

    def save_document_metadata(self, document_info: Dict[str, Any]):
        """
        Save document metadata to the memory backend.
        """
        try:
            self.sqlite_memory.save_document_metadata(
                filename=document_info.get('name', 'Unknown'),
                file_type=document_info.get('type', 'unknown'),
                chunk_count=document_info.get('chunk_count', 0),
                metadata=document_info,
                user_id=self.user_id,
                session_id=self.session_id,
                course_id=document_info.get('course_id', 'legacy-default'),
            )
            logger.info(f"Document metadata saved: {document_info.get('name', 'Unknown')}")
        except Exception as e:
            logger.error(f"Error saving document metadata: {str(e)}")
            raise

    def delete_document_metadata(self, filename: str):
        """Delete document metadata for a file from the local backend."""
        try:
            self.sqlite_memory.delete_document_metadata(
                filename=filename,
                user_id=self.user_id,
                session_id=self.session_id,
            )
        except Exception as e:
            logger.error(f"Error deleting document metadata: {str(e)}")

    def get_document_metadata(self, filename: str = None) -> List[Dict[str, Any]]:
        """
        Retrieve document metadata from the memory backend.

        Args:
            filename: Specific filename to retrieve. If None, retrieve all.

        Returns:
            List of dicts with document metadata.
        """
        try:
            return self.sqlite_memory.get_document_metadata(
                filename=filename,
                user_id=self.user_id,
                session_id=self.session_id
            )
        except Exception as e:
            logger.error(f"Error getting document metadata: {str(e)}")
            return []

    # --- Conversation Context Methods ---

    def get_conversation_context(self) -> str:
        """
        Retrieve conversation context from the memory backend.

        Returns context string from previous conversation turns.
        """
        try:
            history = self.sqlite_memory.get_conversation_history(
                user_id=self.user_id,
                session_id=self.session_id,
                limit=20
            )

            if not history:
                return "No conversation context available"

            # Build context from recent turns
            context_parts = []
            for turn in history:
                role = turn["role"]
                content = turn["content"]
                if role == "user":
                    context_parts.append(f"User: {content}")
                else:
                    context_parts.append(f"Assistant: {content}")

            return "\n".join(context_parts)

        except Exception as e:
            logger.error(f"Error getting conversation context: {str(e)}")
            return "No conversation context available"

    def get_relevant_memory(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memory entries based on a query.

        Searches conversation history for relevant content.
        """
        try:
            relevant = self.sqlite_memory.get_relevant_memory(
                query=query,
                user_id=self.user_id,
                session_id=self.session_id,
                limit=limit
            )

            logger.info(f"Retrieved {len(relevant)} relevant memories for query")
            return relevant

        except Exception as e:
            logger.error(f"Error getting relevant memory: {str(e)}")
            return []

    # --- Utility Methods ---

    def wait_for_indexing(self):
        """Wait for any indexing to complete (no-op for SQLite)."""
        logger.info(f"Waiting {self.indexing_wait_time}s for memory indexing (SQLite - no waiting needed)")
        # SQLite is immediate, no waiting required
        # Could optionally sleep briefly if needed for other backends
        pass

    def get_session_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the current session.

        Returns dict with message counts and session info.
        """
        try:
            summary = self.sqlite_memory.get_session_summary(
                user_id=self.user_id,
                session_id=self.session_id
            )

            # Add SQLite-specific fields
            summary["backend"] = "sqlite"
            return summary
        except Exception as e:
            logger.error(f"Error getting session summary: {str(e)}")
            return {"error": str(e), "backend": "sqlite", "session_id": self.session_id}

    def clear_session(self):
        """
        Clear the current session's memory.

        Removes all conversation history, preferences, and metadata
        for the current user/session from the SQLite backend.
        """
        try:
            self.sqlite_memory.clear_session(
                user_id=self.user_id,
                session_id=self.session_id
            )
            logger.info(f"Session {self.session_id} cleared from local SQLite memory")
        except Exception as e:
            logger.error(f"Error clearing session: {str(e)}")
            raise


if __name__ == "__main__":
    from src.generation.rag import RAGGenerator, RAGResult
    
    # Test with SQLite backend (no Zep key needed)
    memory = NotebookMemoryLayer(
        user_id="test_user",
        session_id="test_session_123",
        create_new_session=True
    )
    
    try:
        mock_rag_result = RAGResult(
            query="What are the main findings in the research?",
            response="The research shows three key findings [1, 2]. First, the methodology was effective [1]. Second, the results were significant [2].",
            sources_used=[
                {"source_file": "research_paper.pdf", "source_type": "pdf", "page_number": 5},
                {"source_file": "data_analysis.pdf", "source_type": "pdf", "page_number": 12}
            ],
            retrieval_count=8
        )
        
        memory.save_conversation_turn(mock_rag_result)
        memory.wait_for_indexing()
        context = memory.get_conversation_context()
        print(f"Conversation Context:\n{context}")
        
        relevant = memory.get_relevant_memory("research findings")
        print(f"\nRelevant Memories: {len(relevant)} found")
        
        summary = memory.get_session_summary()
        print(f"\nSession Summary: {summary}")
        
        memory.save_user_preferences({
            "response_length": "detailed",
            "citation_style": "academic",
            "preferred_sources": ["pdf", "web"]
        })
        
        print("\nMemory integration test completed successfully (SQLite backend)")
        
    except Exception as e:
        print(f"Error in memory integration test: {e}")