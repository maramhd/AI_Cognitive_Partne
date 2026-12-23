import hashlib
import re
import sqlite3
from pathlib import Path

import numpy as np

from src.courses.course_material_service import CourseMaterialService
from src.document_processing.unified_processor import UnifiedDocumentProcessor
from src.embeddings.embedding_generator import EmbeddedChunk
from src.vector_database.faiss_vector_db import FAISSVectorStore


class TestEmbeddings:
    embedding_model = "test-delete-model"

    def get_model_name(self):
        return self.embedding_model

    def get_embedding_dimension(self):
        return 16

    def generate_embeddings(self, chunks):
        result = []
        for chunk in chunks:
            vector = self._vector(chunk.content)
            result.append(EmbeddedChunk(
                chunk=chunk,
                embedding=vector,
                embedding_model=self.embedding_model,
            ))
        return result

    def generate_query_embedding(self, text):
        return self._vector(text)

    @staticmethod
    def _vector(text):
        vector = np.zeros(16, dtype=np.float32)
        for token in re.findall(r"[\w]+", text.casefold()):
            index = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % 16
            vector[index] += 1
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector


def test_delete_material_removes_source_images_and_placement(tmp_path):
    embeddings = TestEmbeddings()
    store = FAISSVectorStore(
        index_path=str(tmp_path / "faiss_index.bin"),
        meta_db_path=str(tmp_path / "local_memory.db"),
        embedding_dim=embeddings.get_embedding_dimension(),
    )
    store.ensure_course("course-delete", title="Delete Test")
    service = CourseMaterialService(
        vector_store=store,
        embedding_generator=embeddings,
        data_dir=str(tmp_path),
        document_processor=UnifiedDocumentProcessor(),
    )
    result = service.import_document(
        "lecture.txt",
        b"Customer segmentation divides a market into groups.",
        "course-delete",
    )
    document = result["document"]

    image_id = "image-delete-test"
    image_path = (
        tmp_path
        / "course_materials"
        / service._course_storage_key("course-delete")
        / document["doc_id"]
        / "images"
        / "image-delete-test.png"
    )
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"test image bytes")
    relative_image = image_path.relative_to(tmp_path).as_posix()
    store.register_image(
        image_id=image_id,
        doc_id=document["doc_id"],
        course_id="course-delete",
        source_filename="lecture.txt",
        stored_path=relative_image,
        processing_status="ready",
    )

    from src.courses.course_structure_service import ensure_course_structure_tables
    ensure_course_structure_tables(str(tmp_path / "local_memory.db"))
    conn = sqlite3.connect(str(tmp_path / "local_memory.db"))
    conn.execute(
        """INSERT INTO course_material_links
           (doc_id, course_id, display_name, updated_at)
           VALUES (?, ?, 'Lecture', '2026-01-01')""",
        (document["doc_id"], "course-delete"),
    )
    conn.commit()
    conn.close()
    source_path = service._resolve_file_path(document)
    assert source_path and source_path.exists()

    service.delete_material(document["doc_id"], "course-delete")

    assert not source_path.exists()
    assert not image_path.exists()
    assert store.list_documents() == []
    assert store.list_images("course-delete") == []
    conn = sqlite3.connect(str(tmp_path / "local_memory.db"))
    assert conn.execute("SELECT COUNT(*) FROM course_material_links").fetchone()[0] == 0
    conn.close()
    assert store.consistency_check()["consistent"]
    store._db.close()


def test_delete_image_removes_file_before_metadata(tmp_path):
    store = FAISSVectorStore(
        index_path=str(tmp_path / "faiss_index.bin"),
        meta_db_path=str(tmp_path / "local_memory.db"),
        embedding_dim=16,
    )
    store.ensure_course("course-image", title="Image Test")
    doc_id = store.register_document(
        filename="image.png",
        file_hash="hash-image",
        file_size=1,
        source_type="png",
        total_pages=0,
        course_id="course-image",
    )
    image_path = tmp_path / "course_materials" / "test-image.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"image")
    store.register_image(
        image_id="image-1",
        doc_id=doc_id,
        course_id="course-image",
        source_filename="image.png",
        stored_path=image_path.relative_to(tmp_path).as_posix(),
    )

    assert store.delete_image("image-1")
    assert not image_path.exists()
    assert store.get_image("image-1") is None
    store._db.close()
