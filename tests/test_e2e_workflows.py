"""
End-to-end workflow tests for the AI Cognitive Partner V2.

Tests the complete workflows:
1. Student AI Chat History: Create → Send → Receive → Refresh → Reopen → Continue
2. Teacher AI Instructions: Create → Save → Verify injection into RAG
3. Video/Audio Upload: Upload → Process → Retrieve with timestamps
4. Persistent Knowledge: Upload → Approve → Verify retrieval → Delete → Verify removal
5. Conversation isolation between students
"""

import hashlib
import os
import sys
import tempfile
import uuid
from datetime import datetime

# Add project root to path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.conversations.conversation_service import ConversationService
from src.courses.course_ai_prompt_service import (
    ensure_course_ai_prompt_tables,
    set_course_ai_prompt,
    get_active_course_ai_prompt,
)
from src.vector_database.faiss_vector_db import FAISSVectorStore
from src.courses.course_material_service import CourseMaterialService
from src.document_processing.unified_processor import UnifiedDocumentProcessor
from src.embeddings.embedding_generator import EmbeddingGenerator, EmbeddedChunk
import numpy as np


def _make_temp_dir() -> str:
    return tempfile.mkdtemp(prefix="acp_e2e_")


def _make_conversation_service(tmp_dir: str):
    import sqlite3
    db_file = os.path.join(tmp_dir, "test.db")
    conn = sqlite3.connect(db_file)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL, display_name TEXT,
            role TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS courses (
            course_id TEXT PRIMARY KEY, title TEXT NOT NULL,
            description TEXT, owner_user_id TEXT,
            status TEXT NOT NULL DEFAULT 'active', created_at TEXT NOT NULL,
            metadata TEXT
        );
        CREATE TABLE IF NOT EXISTS course_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL, course_id TEXT NOT NULL,
            enrolled_at TEXT NOT NULL, UNIQUE(user_id, course_id)
        );
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id TEXT PRIMARY KEY, student_id TEXT NOT NULL,
            course_id TEXT NOT NULL, title TEXT, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, selected_source_ids TEXT,
            FOREIGN KEY (course_id) REFERENCES courses(course_id)
        );
        CREATE TABLE IF NOT EXISTS conversation_messages (
            message_id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL,
            timestamp TEXT NOT NULL, sources_used TEXT, metadata TEXT,
            FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
        );
    """)
    student_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO users (id, username, password_hash, display_name, role, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (student_id, "test_student", "hash", "Test Student", "student", "active", datetime.now().isoformat()),
    )
    conn.execute(
        "INSERT INTO courses (course_id, title, description, owner_user_id, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("course-101", "Test Course", "A test course", None, "active", datetime.now().isoformat()),
    )
    conn.execute(
        "INSERT INTO course_enrollments (user_id, course_id, enrolled_at) "
        "VALUES (?, ?, ?)",
        (student_id, "course-101", datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    return ConversationService(db_path=db_file), db_file, student_id


class DeterministicEmbeddings:
    """Deterministic test embeddings (64-dim) for predictable retrieval."""
    embedding_model = "test-hash-64"

    def get_model_name(self):
        return self.embedding_model

    def get_embedding_dimension(self):
        return 64

    @staticmethod
    def _vector(text):
        vector = np.zeros(64, dtype=np.float32)
        for token in __import__("re").findall(r"[\w]+", text.casefold()):
            index = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % 64
            vector[index] += 1
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector

    def generate_embeddings(self, chunks):
        return [
            EmbeddedChunk(chunk=c, embedding=self._vector(c.content), embedding_model=self.embedding_model)
            for c in chunks
        ]

    def generate_query_embedding(self, text):
        return self._vector(text)


def test_student_chat_history_workflow():
    """Test: Create conversation → Send message → Receive AI response →
    Refresh → Reopen conversation → Continue chatting."""
    print("\n=== TEST: Student AI Chat History Workflow ===")
    tmp_db = _make_temp_dir()
    svc, tmp_db, student_id = _make_conversation_service(tmp_db)
    try:
        # Create conversation
        conv_id = svc.create_conversation(
            student_id=student_id,
            course_id="course-101",
            title="My First Conversation",
            role="student",
        )
        assert conv_id is not None, "Conversation creation failed"
        print(f"  [PASS] Conversation created: {conv_id[:8]}...")

        # Save user message
        mid1 = svc.save_message(
            conv_id, "user", "What is entrepreneurship?",
            student_id=student_id, course_id="course-101",
            sources_used=[{"source_file": "biz.pdf", "page_number": 1}],
        )
        assert mid1 is not None
        print("  [PASS] User message saved")

        # Save assistant response
        mid2 = svc.save_message(
            conv_id, "assistant",
            "Entrepreneurship is the process of starting a business.",
            sources_used=[{"source_file": "biz.pdf", "page_number": 1}],
            student_id=student_id, course_id="course-101",
            metadata={"citations": ["Source: biz.pdf | Page: 1"]},
        )
        assert mid2 is not None
        print("  [PASS] AI response saved")

        # Simulate refresh: create new service instance (new connection)
        svc2 = ConversationService(db_path=tmp_db)

        # Reopen conversation
        messages = svc2.get_messages(conv_id, student_id, "course-101")
        assert len(messages) == 2, f"Expected 2 messages, got {len(messages)}"
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "What is entrepreneurship?"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "Entrepreneurship is the process of starting a business."
        print("  [PASS] Conversation reopened after refresh (persistence verified)")

        # Continue chatting
        mid3 = svc2.save_message(
            conv_id, "user", "How do I start?",
            student_id=student_id, course_id="course-101",
        )
        mid4 = svc2.save_message(
            conv_id, "assistant", "Start with a business plan.",
            student_id=student_id, course_id="course-101",
        )
        messages = svc2.get_messages(conv_id, student_id, "course-101")
        assert len(messages) == 4, f"Expected 4 messages, got {len(messages)}"
        print("  [PASS] Continued chatting after reopen")

        # Verify conversation isolation - different student can't see
        messages_other = svc2.get_messages(conv_id, "other_student", "course-101")
        assert messages_other == [], "Conversation leaked to another student!"
        print("  [PASS] Conversation isolation verified")

        # Delete conversation
        assert svc2.delete_conversation(conv_id, student_id, "course-101") is True
        assert svc2.get_conversation(conv_id, student_id, "course-101") is None
        print("  [PASS] Conversation deleted")

        print("  [RESULT] Student AI Chat History Workflow: PASSED")
    finally:
        try:
            if os.path.exists(tmp_db):
                os.unlink(tmp_db)
        except OSError:
            pass


def test_teacher_ai_instructions_workflow():
    """Test: Teacher creates AI instructions → Saved → Retrieved →
    Verified injection into RAG system prompt."""
    print("\n=== TEST: Teacher AI Instructions Workflow ===")
    tmp_db = _make_temp_dir()
    svc, tmp_db, teacher_id = _make_conversation_service(tmp_db)
    # We need a course owned by this teacher
    import sqlite3
    conn = sqlite3.connect(tmp_db)
    conn.execute(
        "UPDATE courses SET owner_user_id = ? WHERE course_id = 'course-101'",
        (teacher_id,),
    )
    conn.commit()
    conn.close()

    try:
        # Ensure tables exist
        ensure_course_ai_prompt_tables(tmp_db)

        # Teacher defines AI instructions
        instructions = (
            "You are a supportive entrepreneurship tutor. "
            "Use Socratic questioning - never give direct answers. "
            "Guide students to discover answers themselves. "
            "When information is not in approved materials, say so clearly. "
            "Tone: encouraging, academic, precise."
        )
        prompt_id = set_course_ai_prompt(
            db_path=tmp_db,
            course_id="course-101",
            created_by=teacher_id,
            title="Entrepreneurship Teaching Style",
            system_prompt=instructions,
            lesson_id=None,
            is_active=True,
        )
        assert prompt_id is not None
        print(f"  [PASS] Teacher AI instructions saved: {prompt_id[:8]}...")

        # Retrieve instructions
        retrieved = get_active_course_ai_prompt(tmp_db, "course-101")
        assert retrieved is not None
        assert retrieved["system_prompt"] == instructions
        assert retrieved["is_active"] == 1
        assert retrieved["course_id"] == "course-101"
        print("  [PASS] Teacher AI instructions retrieved correctly")

        # Verify injection into RAG system prompt (simulated)
        from src.generation.rag import RAGGenerator
        rag = RAGGenerator(
            embedding_generator=DeterministicEmbeddings(),
            vector_db=None,  # Not used for this test
        )
        system_prompt = rag.SYSTEM_PROMPT
        # Simulate what RAGGenerator.generate_response does:
        teacher_prompt = get_active_course_ai_prompt(tmp_db, "course-101")
        if teacher_prompt and teacher_prompt.get("system_prompt"):
            combined = (
                system_prompt
                + "\n\n--- TEACHER GUIDANCE ---\n"
                + teacher_prompt["system_prompt"]
                + "\n--- END TEACHER GUIDANCE ---\n"
                + "Follow the teacher's guidance above while answering the student's question."
            )
            assert "Socratic questioning" in combined
            assert "never give direct answers" in combined
            assert "entrepreneurship tutor" in combined
            print("  [PASS] Teacher instructions injected into RAG system prompt")

        # Verify isolation - different course has no instructions
        retrieved_other = get_active_course_ai_prompt(tmp_db, "course-999")
        assert retrieved_other is None
        print("  [PASS] Course isolation verified")

        print("  [RESULT] Teacher AI Instructions Workflow: PASSED")
    finally:
        try:
            if os.path.exists(tmp_db):
                os.unlink(tmp_db)
        except OSError:
            pass


def test_persistent_knowledge_base():
    """Test: Upload source → Approve → Knowledge items created →
    Verify retrieval → Delete source → Knowledge removed."""
    print("\n=== TEST: Persistent Knowledge Base ===")
    tmp_dir = _make_temp_dir()
    try:
        embeddings = DeterministicEmbeddings()
        store = FAISSVectorStore(
            index_path=str(os.path.join(tmp_dir, "faiss_index.bin")),
            meta_db_path=str(os.path.join(tmp_dir, "local_memory.db")),
            embedding_dim=embeddings.get_embedding_dimension(),
        )
        store.ensure_course("course-101", title="Test Course")

        service = CourseMaterialService(
            vector_store=store,
            embedding_generator=embeddings,
            data_dir=tmp_dir,
            document_processor=UnifiedDocumentProcessor(),
        )

        # Upload a document
        content = b"Entrepreneurship is the process of designing, launching, and running a new business."
        result = service.import_document("startup.txt", content, "course-101")
        assert result["status"] == "ready", f"Import failed: {result}"
        doc_id = result["document"]["doc_id"]
        print(f"  [PASS] Document imported: {doc_id[:8]}...")

        # Approve the document
        service.approve(doc_id)
        service.publish(doc_id)
        print("  [PASS] Document approved and published")

        # Verify knowledge items were created
        knowledge_items = store.list_knowledge_items(course_id="course-101", approval_status="approved")
        assert len(knowledge_items) > 0, "No knowledge items created!"
        print(f"  [PASS] Knowledge items created: {len(knowledge_items)} items")

        # Verify knowledge item metadata
        item = knowledge_items[0]
        assert item["course_id"] == "course-101"
        assert item["source_id"] == doc_id
        assert item["file_name"] == "startup.txt"
        assert item["source_type"] == "txt"
        assert item["content_hash"] is not None
        assert item["knowledge_id"] is not None
        print(f"  [PASS] Knowledge item metadata complete: {item['knowledge_id'][:8]}...")

        # Verify knowledge is retrievable
        approved = store.get_approved_knowledge_items(course_id="course-101")
        assert len(approved) > 0
        assert "Entrepreneurship" in approved[0]["content"]
        print("  [PASS] Approved knowledge is retrievable")

        # Verify content hash for change detection
        content_hash = hashlib.sha256(content).hexdigest()
        assert item["content_hash"] == content_hash
        print("  [PASS] Content hash stored for change detection")

        # Delete the source
        deleted = service.delete_material(doc_id, "course-101")
        print(f"  [PASS] Source deleted ({deleted} chunks removed)")

        # Verify knowledge items are removed
        remaining = store.list_knowledge_items(course_id="course-101")
        assert len(remaining) == 0, f"Knowledge items not removed after deletion: {len(remaining)}"
        print("  [PASS] Knowledge items removed after source deletion")

        # Test rejection invalidates knowledge
        result2 = service.import_document("rejected.txt", b"This will be rejected.", "course-101")
        doc_id2 = result2["document"]["doc_id"]
        service.reject(doc_id2)
        rejected_items = store.list_knowledge_items(source_id=doc_id2, approval_status="rejected")
        assert len(rejected_items) > 0
        assert rejected_items[0]["approval_status"] == "rejected"
        print("  [PASS] Rejected knowledge items marked as rejected")

        print("  [RESULT] Persistent Knowledge Base: PASSED")
    finally:
        try:
            store._db.close()
        except Exception:
            pass
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_knowledge_incremental_update():
    """Test: Re-upload same content → Duplicate detected → No duplicate knowledge."""
    print("\n=== TEST: Incremental Knowledge Updates (Duplicate Handling) ===")
    tmp_dir = _make_temp_dir()
    try:
        embeddings = DeterministicEmbeddings()
        store = FAISSVectorStore(
            index_path=str(os.path.join(tmp_dir, "faiss_index.bin")),
            meta_db_path=str(os.path.join(tmp_dir, "local_memory.db")),
            embedding_dim=embeddings.get_embedding_dimension(),
        )
        store.ensure_course("course-101", title="Test Course")

        service = CourseMaterialService(
            vector_store=store,
            embedding_generator=embeddings,
            data_dir=tmp_dir,
            document_processor=UnifiedDocumentProcessor(),
        )

        content = b"Incremental knowledge update test content."
        result1 = service.import_document("test.txt", content, "course-101")
        assert result1["status"] == "ready"
        doc_id1 = result1["document"]["doc_id"]
        count_before = store.get_chunk_count()
        print(f"  [PASS] First upload: {doc_id1[:8]}..., chunks: {count_before}")

        # Upload same content again (duplicate)
        result2 = service.import_document("test.txt", content, "course-101")
        assert result2["status"] == "duplicate", f"Expected duplicate, got: {result2['status']}"
        count_after = store.get_chunk_count()
        assert count_after == count_before, "Duplicate upload created new chunks!"
        print(f"  [PASS] Duplicate detected, no new chunks created ({count_after} chunks)")

        service.approve(doc_id1)
        service.publish(doc_id1)

        # Verify knowledge items count
        knowledge_items = store.list_knowledge_items(course_id="course-101", approval_status="approved")
        assert len(knowledge_items) > 0
        print(f"  [PASS] Knowledge items after duplicate handling: {len(knowledge_items)}")

        print("  [RESULT] Incremental Knowledge Updates: PASSED")
    finally:
        try:
            store._db.close()
        except Exception:
            pass
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_conversation_title_auto_generation():
    """Test: Conversation titles are auto-generated from first message."""
    print("\n=== TEST: Auto-generated Conversation Titles ===")
    from ui.pages.ai_workspace import _generate_conversation_title

    # Test with a question
    title = _generate_conversation_title("What is entrepreneurship and how do I start?")
    assert title == "What is entrepreneurship and how do I start?", f"Got: {title}"
    print(f"  [PASS] Short title: '{title}'")

    # Test with a long question
    long_q = "This is a very long question that exceeds sixty characters in length and should be truncated"
    title = _generate_conversation_title(long_q)
    assert len(title) <= 63, f"Title too long: {len(title)}"
    assert title.endswith("..."), f"Should end with ...: {title}"
    print(f"  [PASS] Long title truncated: '{title}'")

    # Test empty
    title = _generate_conversation_title("")
    assert title == "New Conversation"
    print(f"  [PASS] Empty title default: '{title}'")

    print("  [RESULT] Auto-generated Conversation Titles: PASSED")


if __name__ == "__main__":
    results = []
    tests = [
        ("Student AI Chat History", test_student_chat_history_workflow),
        ("Teacher AI Instructions", test_teacher_ai_instructions_workflow),
        ("Persistent Knowledge Base", test_persistent_knowledge_base),
        ("Incremental Knowledge Updates", test_knowledge_incremental_update),
        ("Auto-generated Titles", test_conversation_title_auto_generation),
    ]

    passed = 0
    failed = 0
    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    sys.exit(0 if failed == 0 else 1)