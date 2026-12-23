import hashlib
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

from src.courses.course_material_service import CourseMaterialService
from src.document_processing.unified_processor import UnifiedDocumentProcessor
from src.embeddings.embedding_generator import EmbeddedChunk
from src.vector_database.faiss_vector_db import FAISSVectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "sourses"
PDF_NAMES = ("Лекция 2.pdf", "УМК-en.pdf")

pytestmark = pytest.mark.skipif(
    not all((SOURCE_DIR / name).exists() for name in PDF_NAMES),
    reason="Sample PDFs are local runtime data and are not included in GitHub.",
)


class DeterministicTestEmbeddings:
    embedding_model = "test-multilingual-hash"

    def get_model_name(self):
        return self.embedding_model

    def get_embedding_dimension(self):
        return 64

    @staticmethod
    def _vector(text):
        vector = np.zeros(64, dtype=np.float32)
        for token in re.findall(r"[\w]+", text.casefold()):
            index = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % 64
            vector[index] += 1
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector

    def generate_embeddings(self, chunks):
        return [
            EmbeddedChunk(
                chunk=chunk,
                embedding=self._vector(chunk.content),
                embedding_model=self.embedding_model,
            )
            for chunk in chunks
        ]

    def generate_query_embedding(self, text):
        return self._vector(text)


def _service(data_dir, embedding_generator=None):
    generator = embedding_generator or DeterministicTestEmbeddings()
    store = FAISSVectorStore(
        index_path=str(data_dir / "faiss_index.bin"),
        meta_db_path=str(data_dir / "local_memory.db"),
        embedding_dim=generator.get_embedding_dimension(),
    )
    return store, CourseMaterialService(
        vector_store=store,
        embedding_generator=generator,
        data_dir=str(data_dir),
        document_processor=UnifiedDocumentProcessor(),
    )


def test_real_pdf_teacher_student_workflow_and_restart(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("practical-entrepreneurship-test", title="Practical Entrepreneurship Test")
    store.ensure_course("other-course", title="Other Course")
    store.enroll_student("practical-entrepreneurship-test", "Test Student")

    source_bytes = {
        name: (SOURCE_DIR / name).read_bytes()
        for name in PDF_NAMES
    }
    results = {
        name: service.import_pdf(
            name, content, "practical-entrepreneurship-test"
        )
        for name, content in source_bytes.items()
    }

    expected_chunks = {"Лекция 2.pdf": 24, "УМК-en.pdf": 15}
    for name in PDF_NAMES:
        document = results[name]["document"]
        assert results[name]["status"] == "ready"
        assert document["status"] == "ready"
        assert document["governance_status"] == "pending_review"
        assert document["enabled"] is False
        # Minimum expected chunks. When a vision model (moondream) is
        # installed, image extraction adds an optional visual-description
        # chunk per image, so the real count can be higher.
        assert document["chunk_count"] >= expected_chunks[name]
        assert document["total_pages"] == (13 if name == "Лекция 2.pdf" else 8)

    assert service.list_student_materials(
        "Test Student", "practical-entrepreneurship-test"
    ) == []
    assert store.search(
        DeterministicTestEmbeddings._vector("ETL"),
        course_id="practical-entrepreneurship-test",
        approved_only=True,
    ) == []

    first_doc = results["Лекция 2.pdf"]["document"]["doc_id"]
    service.approve(first_doc)
    assert service.list_student_materials(
        "Test Student", "practical-entrepreneurship-test"
    ) == []
    service.publish(first_doc)

    second_doc = results["УМК-en.pdf"]["document"]["doc_id"]
    service.approve(second_doc)
    service.publish(second_doc)
    materials = service.list_student_materials(
        "Test Student", "practical-entrepreneurship-test"
    )
    assert {material["filename"] for material in materials} == set(PDF_NAMES)
    assert service.list_student_materials("Other Student") == []
    assert service.list_student_materials("Test Student", "other-course") == []
    with pytest.raises(PermissionError):
        service.read_student_pdf("Other Student", first_doc)

    for name in PDF_NAMES:
        material = next(item for item in materials if item["filename"] == name)
        assert service.read_student_pdf("Test Student", material["doc_id"]) == source_bytes[name]
        page_png = service.render_student_pdf_page(
            "Test Student", material["doc_id"], 1
        )
        assert page_png.startswith(b"\x89PNG\r\n\x1a\n")

    before_count = store.get_document_count()
    duplicate = service.import_pdf(
        "Лекция 2.pdf",
        source_bytes["Лекция 2.pdf"],
        "practical-entrepreneurship-test",
    )
    assert duplicate["status"] == "duplicate"
    assert store.get_document_count() == before_count
    assert store.consistency_check()["consistent"]

    store._db.close()
    reopened_store, reopened_service = _service(tmp_path)
    persisted = reopened_service.list_student_materials(
        "Test Student", "practical-entrepreneurship-test"
    )
    assert {item["filename"] for item in persisted} == set(PDF_NAMES)
    assert all(item["governance_status"] == "approved" for item in persisted)
    assert all(item["enabled"] for item in persisted)
    assert reopened_service.read_student_pdf(
        "Test Student", persisted[0]["doc_id"]
    )
    assert reopened_store.consistency_check()["consistent"]
    reopened_store._db.close()


def test_invalid_pdf_persists_processing_error_without_publication(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    invalid_pdf = b"%PDF-1.7\nnot a real PDF"

    with pytest.raises(RuntimeError, match="Could not process"):
        service.import_pdf("broken.pdf", invalid_pdf, "course-a")

    document = store.list_documents()[0]
    assert document["filename"] == "broken.pdf"
    assert document["status"] == "processing_error"
    assert document["governance_status"] == "pending_review"
    assert not document["enabled"]
    assert document["metadata"]["processing_error"]
    assert service.list_student_materials("Student A", "course-a") == []
    store._db.close()


def test_incompatible_course_embedding_model_blocks_new_pdf(tmp_path):
    first_store, first_service = _service(tmp_path)
    first_store.ensure_course("course-a", title="Course A")
    content = (SOURCE_DIR / "УМК-en.pdf").read_bytes()
    first_service.import_pdf("УМК-en.pdf", content, "course-a")
    first_store._db.close()

    class OtherModelEmbeddings(DeterministicTestEmbeddings):
        embedding_model = "different-model"

    second_store, second_service = _service(tmp_path, OtherModelEmbeddings())
    with pytest.raises(RuntimeError, match="Embedding compatibility check failed"):
        second_service.import_pdf("second.pdf", content + b" ", "course-a")
    assert len(second_store.list_documents()) == 2
    failed = next(
        document
        for document in second_store.list_documents()
        if document["filename"] == "second.pdf"
    )
    assert failed["status"] == "processing_error"
    second_store._db.close()


def test_faiss_row_ids_advance_past_orphaned_vectors(tmp_path):
    store, _ = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    orphan = np.zeros((1, 64), dtype=np.float32)
    orphan[0, 0] = 1
    store.index.add_with_ids(orphan, np.array([50], dtype=np.int64))
    faiss.write_index(store.index, str(store.index_path))
    store._db.close()

    reopened, _ = _service(tmp_path)
    assert reopened._next_row_id == 51
    assert reopened.consistency_check()["orphaned_entries"] == 1
    reopened._db.close()


def test_material_ingestion_blocks_without_mutating_orphaned_faiss_vectors(tmp_path):
    store, service = _service(tmp_path)
    store.ensure_course("course-a", title="Course A")
    orphan = np.zeros((1, 64), dtype=np.float32)
    orphan[0, 0] = 1
    store.index.add_with_ids(orphan, np.array([50], dtype=np.int64))

    with pytest.raises(RuntimeError, match="controlled recovery workflow"):
        service.import_pdf(
            "УМК-en.pdf",
            (SOURCE_DIR / "УМК-en.pdf").read_bytes(),
            "course-a",
        )

    health = store.consistency_check()
    assert not health["consistent"]
    assert health["orphaned_entries"] == 1
    assert health["faiss_vector_count"] == 1
    assert health["sqlite_chunk_count"] == 0
    store._db.close()
