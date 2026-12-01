"""Course-scoped document processing, governance, and student access."""

import hashlib
import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf

logger = logging.getLogger(__name__)

from src.document_processing.unified_processor import UnifiedDocumentProcessor
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.security.security import (
    AUDIO_EXTENSIONS,
    DEFAULT_MAX_FILE_SIZE,
    DEFAULT_MAX_VIDEO_SIZE,
    VIDEO_EXTENSIONS,
    sanitize_filename,
    validate_upload,
)
from src.vector_database.faiss_vector_db import FAISSVectorStore
from src.courses.knowledge_version_service import record_knowledge_version


class CourseMaterialService:
    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedding_generator: EmbeddingGenerator,
        data_dir: str,
        document_processor: Optional[UnifiedDocumentProcessor] = None,
        max_upload_size: int = DEFAULT_MAX_FILE_SIZE,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.data_dir = Path(data_dir).resolve()
        self.document_processor = document_processor or UnifiedDocumentProcessor()
        self.max_upload_size = max_upload_size

    @staticmethod
    def _course_storage_key(course_id: str) -> str:
        return hashlib.sha256(course_id.encode("utf-8")).hexdigest()[:24]

    def _persist_file(
        self, course_id: str, doc_id: str, filename: str, content: bytes
    ) -> str:
        filename = sanitize_filename(filename)
        relative_path = (
            Path("course_materials")
            / self._course_storage_key(course_id)
            / doc_id
            / filename
        )
        destination = (self.data_dir / relative_path).resolve()
        try:
            destination.relative_to(self.data_dir)
        except ValueError as error:
            raise ValueError("Material storage path escaped the data directory.") from error
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = destination.with_name(destination.name + ".tmp")
        temporary_path.write_bytes(content)
        os.replace(temporary_path, destination)
        return relative_path.as_posix()

    def _resolve_file_path(self, document: Dict[str, Any]) -> Optional[Path]:
        relative_path = document.get("metadata", {}).get("stored_file")
        if not relative_path:
            return None
        try:
            relative = Path(relative_path)
            if relative.is_absolute() or ".." in relative.parts:
                return None
            resolved = (self.data_dir / relative).resolve()
            resolved.relative_to(self.data_dir)
        except (ValueError, OSError):
            return None
        return resolved if resolved.is_file() else None

    def import_document(
        self, filename: str, content: bytes, course_id: str
    ) -> Dict[str, Any]:
        """Import a course material of any supported format.

        Unified ingestion workflow:
          File Upload -> Validation -> Type Detection -> Extraction ->
          Chunking -> Embedding -> FAISS Indexing -> SQLite Persistence ->
          Integrity Verification -> Ready for Retrieval

        Returns a result dict with status: "ready" | "duplicate" |
        "duplicate_other_course", plus the document record.
        """
        from src.document_processing.doc_processor import DocumentChunk

        # Video files are allowed up to 100 MB; other documents up to 50 MB.
        ext = Path(filename).suffix.lower()
        max_size = DEFAULT_MAX_VIDEO_SIZE if ext in VIDEO_EXTENSIONS else self.max_upload_size
        valid, message = validate_upload(filename, len(content), max_size)
        if not valid:
            raise ValueError(message)

        ext = Path(filename).suffix.lower()
        supported_exts = {
            ".pdf", ".txt", ".md", ".docx", ".pptx", ".xlsx", ".csv",
            ".png", ".jpg", ".jpeg", ".webp",
        } | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
        if ext not in supported_exts:
            raise ValueError(f"Unsupported file format: {ext}")

        if b"%PDF-" in content[:1024] and ext != ".pdf":
            raise ValueError("The uploaded file does not match its declared format.")

        if not self.vector_store.get_course(course_id):
            raise ValueError(f"Unknown course: {course_id}")

        source_type = ext.lstrip(".")

        file_hash = hashlib.sha256(content).hexdigest()
        existing = self.vector_store.get_document_by_hash(file_hash)
        if existing:
            if not self._resolve_file_path(existing):
                stored_file = self._persist_file(
                    existing["course_id"], existing["doc_id"], filename, content
                )
                self.vector_store.update_document_metadata(
                    existing["doc_id"],
                    {"stored_file": stored_file, "original_filename": filename},
                )
                existing = self.vector_store.get_document_by_hash(file_hash) or existing
            return {
                "status": (
                    "duplicate"
                    if existing["course_id"] == course_id
                    else "duplicate_other_course"
                ),
                "document": existing,
                "message": (
                    f"{filename} is already registered in {existing['course_id']}."
                    if existing["course_id"] != course_id
                    else f"{filename} is already registered in this course."
                ),
            }

        index_health = self.vector_store.consistency_check()
        if not index_health["consistent"]:
            raise RuntimeError(
                "Material ingestion is blocked because the FAISS index and "
                "SQLite chunk metadata are inconsistent. "
                "An administrator must run the controlled recovery workflow. "
                f"Orphaned vectors: {index_health['orphaned_entries']}, "
                f"Missing vectors: {index_health['missing_vectors']}"
            )

        doc_id = hashlib.sha256(
            f"{filename}|{file_hash}".encode("utf-8")
        ).hexdigest()[:32]
        stored_file = self._persist_file(course_id, doc_id, filename, content)

        # Best-effort total page count. For PDFs, count real pages via PyMuPDF
        # so pages without extractable text are still counted. For other formats
        # this is determined from the extracted chunks afterward.
        total_pages = 0
        if source_type == "pdf":
            try:
                import pymupdf
                with pymupdf.open(stream=content, filetype="pdf") as pdf:
                    total_pages = len(pdf)
            except Exception:
                total_pages = 0

        document_metadata = {
            "stored_file": stored_file,
            "original_filename": filename,
            "processing_status": "processing",
            "source_type": source_type,
        }
        doc_id = self.vector_store.register_document(
            filename=filename,
            file_hash=file_hash,
            file_size=len(content),
            source_type=source_type,
            total_pages=0,
            course_id=course_id,
            governance_status="pending_review",
            metadata=document_metadata,
            status="processing",
            enabled=False,
        )

        # Also record in the course_materials table for dashboard/reporting queries.
        try:
            self._upsert_course_material_row(
                doc_id=doc_id,
                course_id=course_id,
                filename=filename,
                file_hash=file_hash,
                file_size=len(content),
                source_type=source_type,
                total_pages=total_pages,
                status="processing",
                governance_status="pending_review",
                publication_status="draft",
                chunk_count=0,
            )
        except Exception as _cm_err:
            logger.warning(
                "Could not insert course_materials row for %s: %s",
                filename, _cm_err,
            )

        try:
            # Extract + chunk through the unified multi-format processor.
            chunks = self.document_processor.process_document(
                str(self.data_dir / Path(stored_file))
            )
            if not chunks:
                raise ValueError(f"No readable content was extracted from {filename}.")

            # --- Image extraction (Stage 4) ---
            # Extract embedded images from PDF/DOCX/PPTX, persist them to the
            # course material directory, register their metadata, and index
            # their OCR text as searchable chunks. Visual understanding
            # requires a vision-language model and is reported separately.
            image_records = []
            try:
                from src.document_processing.image_extractor import extract_images
                image_records = extract_images(
                    str(self.data_dir / Path(stored_file)), filename
                )
            except Exception as image_error:
                logger.warning(
                    f"Image extraction skipped for {filename}: {image_error}"
                )
            image_chunks = []
            for img in image_records:
                try:
                    img_dir = (
                        Path("course_materials")
                        / self._course_storage_key(course_id)
                        / doc_id
                        / "images"
                    )
                    destination = self.data_dir / img_dir / f"{img.image_id}.png"
                    img.stored_path = self._persist_file(
                        course_id, doc_id, f"images/{img.image_id}.png",
                        b"",  # placeholder; replaced below with real bytes
                    )
                    # Write the actual image bytes to the persisted path.
                    real_path = self.data_dir / Path(img.stored_path)
                    img.pil_image.save(real_path, format="PNG")
                except Exception as save_error:
                    logger.warning(
                        f"Could not persist image {img.image_id}: {save_error}"
                    )
                    continue

                try:
                    self.vector_store.register_image(
                        image_id=img.image_id,
                        doc_id=doc_id,
                        course_id=course_id,
                        source_filename=filename,
                        stored_path=img.stored_path,
                        page_number=img.page_number,
                        slide_number=img.slide_number,
                        image_index=img.image_index,
                        image_width=img.width,
                        image_height=img.height,
                        image_mode=img.mode,
                        caption=img.caption,
                        surrounding_text=img.surrounding_text,
                        ocr_text=img.ocr_text,
                        visual_description=getattr(img, "visual_description", None),
                        processing_status="pending",
                    )
                except Exception as reg_error:
                    logger.warning(
                        f"Could not register image {img.image_id}: {reg_error}"
                    )

                if img.content_chunk is not None:
                    image_chunks.append(img.content_chunk)

            # Index image OCR chunks together with text chunks.
            all_chunks = list(chunks) + image_chunks

            existing_models = set(self.vector_store.get_embedding_models(course_id))
            active_model = self.embedding_generator.get_model_name()
            incompatible = {
                model for model in existing_models if model and model != active_model
            }
            if incompatible:
                raise RuntimeError(
                    "Embedding compatibility check failed. The course already "
                    f"contains vectors from {', '.join(sorted(incompatible))}; "
                    f"the active model is {active_model}."
                )

            embedded_chunks = self.embedding_generator.generate_embeddings(all_chunks)
            if len(embedded_chunks) != len(all_chunks):
                raise RuntimeError(
                    "Embedding generation returned an incomplete chunk set."
                )
            self.vector_store.insert_embeddings(
                embedded_chunks,
                doc_id=doc_id,
                source_file=filename,
                source_type=source_type,
                embedding_model=active_model,
                course_id=course_id,
            )

            # --- Persistent knowledge base: create knowledge items ---
            # Each indexed chunk becomes a knowledge item with a stable,
            # content-based ID. Content hashing enables incremental updates
            # and duplicate detection on re-ingestion.
            try:
                course = self.vector_store.get_course(course_id)
                owner_user_id = course.get("owner_user_id") if course else None
                embedding_dim = self.embedding_generator.get_embedding_dimension()
                now = datetime.now().isoformat()

                for ec in embedded_chunks:
                    chunk = ec.chunk
                    content = chunk.content or ""
                    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
                    # Stable, content-based knowledge ID.
                    knowledge_id = hashlib.sha256(
                        f"{doc_id}|{chunk.chunk_index}|{content_hash}".encode("utf-8")
                    ).hexdigest()[:32]

                    # Build timestamp_location for video/audio sources.
                    timestamp_location = None
                    if source_type == "video":
                        ts = chunk.metadata.get("timestamp_display") if chunk.metadata else None
                        if ts:
                            timestamp_location = ts
                    elif source_type == "audio":
                        ts = chunk.metadata.get("timestamp_display") if chunk.metadata else None
                        if ts:
                            timestamp_location = ts

                    self.vector_store.upsert_knowledge_item(
                        knowledge_id=knowledge_id,
                        source_id=doc_id,
                        course_id=course_id,
                        owner_user_id=owner_user_id,
                        source_type=source_type,
                        original_file_id=doc_id,
                        file_name=filename,
                        content_section=None,
                        chunk_id=chunk.chunk_id,
                        content=content,
                        content_hash=content_hash,
                        creation_date=now,
                        processing_date=now,
                        last_updated_date=now,
                        approval_status="pending",
                        version=1,
                        page_number=chunk.page_number,
                        timestamp_location=timestamp_location,
                        embedding_model=active_model,
                        embedding_dimension=embedding_dim,
                    )
            except Exception as _ki_err:
                # Never block material import due to knowledge-item logging.
                logger.warning(
                    "Could not create knowledge items for %s: %s",
                    filename, _ki_err,
                )

            # Best-effort page / slide count from extracted chunks.
            # For PDFs the real page count was already captured above; for other
            # formats derive it from the extracted chunks (pages/slides present).
            if total_pages == 0:
                page_numbers = [
                    c.page_number for c in all_chunks if c.page_number is not None
                ]
                total_pages = max(page_numbers) if page_numbers else 0
            self.vector_store.update_document_page_count(doc_id, total_pages)
            self.vector_store.update_document_metadata(
                doc_id,
                {
                    "processing_status": "ready",
                    "chunk_count": len(all_chunks),
                    "extracted_characters": sum(len(c.content) for c in all_chunks),
                    "image_count": len(image_records),
                    "embedding_model": active_model,
                    "embedding_dimension": self.embedding_generator.get_embedding_dimension(),
                    "text_preview": all_chunks[0].content[:1200] if all_chunks else "",
                },
            )
            self.vector_store.update_document_status(doc_id, "ready")
            # Sync course_materials table with final processing state.
            try:
                document = self._get_document(doc_id)
                self._upsert_course_material_row(
                    doc_id=doc_id,
                    course_id=document["course_id"],
                    filename=document["filename"],
                    file_hash=document["file_hash"],
                    file_size=document.get("file_size", 0),
                    source_type=document.get("source_type", "document"),
                    total_pages=document.get("total_pages", 0),
                    status="ready",
                    governance_status=document.get("governance_status", "pending_review"),
                    publication_status=document.get("metadata", {}).get(
                        "publication_status", "draft"
                    ),
                    chunk_count=len(all_chunks),
                )
            except Exception as _cm_err:
                logger.warning(
                    "Could not sync course_materials row for %s on ready: %s",
                    doc_id, _cm_err,
                )
            # Record additive knowledge version (incremental learning).
            try:
                record_knowledge_version(
                    db_path=str(self.vector_store.meta_db_path),
                    course_id=course_id,
                    doc_id=doc_id,
                    description=f"Added material: {filename}",
                    chunk_count=len(all_chunks),
                    embedding_model=active_model,
                    change_type="addition",
                )
            except Exception as _kv_err:
                # Never block material import due to knowledge-version logging.
                logger.warning(
                    "Could not record knowledge version for %s: %s",
                    filename, _kv_err,
                )
            return {
                "status": "ready",
                "document": next(
                    doc
                    for doc in self.vector_store.list_documents()
                    if doc["doc_id"] == doc_id
                ),
                "message": (
                    f"Processed {filename}: {len(chunks)} text chunks, "
                    f"{len(image_records)} images ({source_type})."
                ),
            }
        except Exception as error:
            self.vector_store.update_document_metadata(
                doc_id,
                {
                    "processing_status": "processing_error",
                    "processing_error": str(error),
                },
            )
            self.vector_store.update_document_status(doc_id, "processing_error")
            self.vector_store.set_governance_status(doc_id, "pending_review")
            self.vector_store.set_source_enabled(doc_id, False)
            # Sync course_materials table with error state.
            try:
                document = self._get_document(doc_id)
                self._upsert_course_material_row(
                    doc_id=doc_id,
                    course_id=document["course_id"],
                    filename=document["filename"],
                    file_hash=document["file_hash"],
                    file_size=document.get("file_size", 0),
                    source_type=document.get("source_type", "document"),
                    total_pages=document.get("total_pages", 0),
                    status="processing_error",
                    governance_status="pending_review",
                    publication_status=document.get("metadata", {}).get(
                        "publication_status", "draft"
                    ),
                    chunk_count=document.get("chunk_count", 0),
                )
            except Exception as _cm_err:
                logger.warning(
                    "Could not sync course_materials row for %s on error: %s",
                    doc_id, _cm_err,
                )
            raise RuntimeError(f"Could not process {filename}: {error}") from error

    def import_pdf(
        self, filename: str, content: bytes, course_id: str
    ) -> Dict[str, Any]:
        """Import a PDF course material (backward-compatible wrapper)."""
        return self.import_document(filename, content, course_id)

    def assign_existing_document(
        self, doc_id: str, course_id: str, filename: str, content: bytes
    ) -> Dict[str, Any]:
        file_hash = hashlib.sha256(content).hexdigest()
        document = next(
            (
                item
                for item in self.vector_store.list_documents()
                if item["doc_id"] == doc_id
            ),
            None,
        )
        if not document or document["file_hash"] != file_hash:
            raise ValueError("The uploaded PDF does not match the existing record.")
        if not self.vector_store.get_course(course_id):
            raise ValueError(f"Unknown course: {course_id}")
        model_names = document.get("embedding_models", [])
        course_models = {
            model
            for model in self.vector_store.get_embedding_models(course_id)
            if model
        }
        if course_models and any(model not in course_models for model in model_names):
            raise RuntimeError(
                "The existing document uses an embedding model incompatible with "
                "the selected course. It cannot be assigned without an approved "
                "migration."
            )

        stored_file = self._persist_file(course_id, doc_id, filename, content)
        self.vector_store.assign_document_to_course(doc_id, course_id)
        self.vector_store.update_document_metadata(
            doc_id,
            {
                "stored_file": stored_file,
                "original_filename": filename,
                "processing_status": "ready",
            },
        )
        self.vector_store.set_governance_status(doc_id, "pending_review")
        self.vector_store.set_source_enabled(doc_id, False)
        document = next(
            item
            for item in self.vector_store.list_documents()
            if item["doc_id"] == doc_id
        )
        return document

    def _upsert_course_material_row(
        self,
        doc_id: str,
        course_id: str,
        filename: str,
        file_hash: str,
        file_size: int,
        source_type: str,
        total_pages: int = 0,
        status: str = "processing",
        governance_status: str = "pending_review",
        publication_status: str = "draft",
        chunk_count: int = 0,
    ) -> None:
        """Insert or update a row in the course_materials table.

        Keeps the dashboard-facing course_materials table in sync with the
        FAISS document registry. Safe: INSERT OR REPLACE, no data loss.
        """
        conn = sqlite3.connect(str(self.vector_store.meta_db_path), timeout=30)
        try:
            conn.execute(
                """INSERT OR REPLACE INTO course_materials
                   (doc_id, course_id, filename, file_hash, file_size,
                    source_type, total_pages, uploaded_at, status,
                    governance_status, publication_status, chunk_count, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc_id,
                    course_id,
                    filename,
                    file_hash,
                    file_size,
                    source_type,
                    total_pages,
                    datetime.now().isoformat(),
                    status,
                    governance_status,
                    publication_status,
                    chunk_count,
                    "{}",
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def approve(self, doc_id: str) -> None:
        document = self._get_document(doc_id)
        if document["status"] != "ready" or document.get("chunk_count", 0) <= 0:
            raise ValueError("Only successfully processed materials can be approved.")
        self.vector_store.set_governance_status(doc_id, "approved")
        self.vector_store.set_source_enabled(doc_id, False)
        # Approve all knowledge items for this source so they become retrievable.
        try:
            self.vector_store.invalidate_knowledge_items_for_source(
                doc_id, status="approved"
            )
        except Exception as _ki_err:
            logger.warning(
                "Could not approve knowledge items for %s: %s",
                doc_id, _ki_err,
            )
        # Sync course_materials table.
        try:
            self._upsert_course_material_row(
                doc_id=doc_id,
                course_id=document["course_id"],
                filename=document["filename"],
                file_hash=document["file_hash"],
                file_size=document.get("file_size", 0),
                source_type=document.get("source_type", "document"),
                total_pages=document.get("total_pages", 0),
                status=document.get("status", "ready"),
                governance_status="approved",
                publication_status=document.get("metadata", {}).get(
                    "publication_status", "draft"
                ),
                chunk_count=document.get("chunk_count", 0),
            )
        except Exception as _cm_err:
            logger.warning(
                "Could not sync course_materials row for %s on approve: %s",
                doc_id, _cm_err,
            )

    def reject(self, doc_id: str) -> None:
        document = self._get_document(doc_id)
        self.vector_store.set_source_enabled(doc_id, False)
        self.vector_store.set_governance_status(doc_id, "rejected")
        # Reject knowledge items so they are no longer retrieved.
        try:
            self.vector_store.invalidate_knowledge_items_for_source(
                doc_id, status="rejected"
            )
        except Exception as _ki_err:
            logger.warning(
                "Could not reject knowledge items for %s: %s",
                doc_id, _ki_err,
            )
        # Sync course_materials table.
        try:
            self._upsert_course_material_row(
                doc_id=doc_id,
                course_id=document["course_id"],
                filename=document["filename"],
                file_hash=document["file_hash"],
                file_size=document.get("file_size", 0),
                source_type=document.get("source_type", "document"),
                total_pages=document.get("total_pages", 0),
                status=document.get("status", "ready"),
                governance_status="rejected",
                publication_status=document.get("metadata", {}).get(
                    "publication_status", "draft"
                ),
                chunk_count=document.get("chunk_count", 0),
            )
        except Exception as _cm_err:
            logger.warning(
                "Could not sync course_materials row for %s on reject: %s",
                doc_id, _cm_err,
            )

    def publish(self, doc_id: str) -> None:
        document = self._get_document(doc_id)
        if document["governance_status"] != "approved":
            raise ValueError("Approve the material before publishing it.")
        if document["status"] != "ready" or document.get("chunk_count", 0) <= 0:
            raise ValueError("Only successfully processed materials can be published.")
        self.vector_store.set_source_enabled(doc_id, True)
        self.vector_store.update_document_metadata(
            doc_id, {"publication_status": "published"}
        )
        # Sync course_materials table.
        try:
            self._upsert_course_material_row(
                doc_id=doc_id,
                course_id=document["course_id"],
                filename=document["filename"],
                file_hash=document["file_hash"],
                file_size=document.get("file_size", 0),
                source_type=document.get("source_type", "document"),
                total_pages=document.get("total_pages", 0),
                status=document.get("status", "ready"),
                governance_status="approved",
                publication_status="published",
                chunk_count=document.get("chunk_count", 0),
            )
        except Exception as _cm_err:
            logger.warning(
                "Could not sync course_materials row for %s on publish: %s",
                doc_id, _cm_err,
            )

    def unpublish(self, doc_id: str) -> None:
        document = self._get_document(doc_id)
        self.vector_store.set_source_enabled(doc_id, False)
        self.vector_store.update_document_metadata(
            doc_id, {"publication_status": "unpublished"}
        )
        # Unpublishing removes knowledge from retrieval but keeps the record.
        try:
            self.vector_store.invalidate_knowledge_items_for_source(
                doc_id, status="removed"
            )
        except Exception as _ki_err:
            logger.warning(
                "Could not invalidate knowledge items for %s: %s",
                doc_id, _ki_err,
            )
        # Sync course_materials table.
        try:
            self._upsert_course_material_row(
                doc_id=doc_id,
                course_id=document["course_id"],
                filename=document["filename"],
                file_hash=document["file_hash"],
                file_size=document.get("file_size", 0),
                source_type=document.get("source_type", "document"),
                total_pages=document.get("total_pages", 0),
                status=document.get("status", "ready"),
                governance_status=document.get("governance_status", "approved"),
                publication_status="unpublished",
                chunk_count=document.get("chunk_count", 0),
            )
        except Exception as _cm_err:
            logger.warning(
                "Could not sync course_materials row for %s on unpublish: %s",
                doc_id, _cm_err,
            )

    def delete_material(self, doc_id: str, course_id: str) -> int:
        """Remove a course document from FAISS/SQLite and delete its stored file.

        Also permanently deletes all knowledge items associated with the
        source so they are no longer retrievable.
        """
        document = self._get_document(doc_id)
        if document["course_id"] != course_id:
            raise PermissionError("The material does not belong to this course.")
        stored_path = self._resolve_file_path(document)
        deleted_chunks = self.vector_store.delete_document(doc_id)
        # Delete from course_materials table.
        try:
            conn = sqlite3.connect(str(self.vector_store.meta_db_path), timeout=30)
            try:
                conn.execute(
                    "DELETE FROM course_materials WHERE doc_id = ?", (doc_id,)
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as _cm_err:
            logger.warning(
                "Could not delete course_materials row for %s: %s",
                doc_id, _cm_err,
            )
        # Delete knowledge items for this source.
        try:
            self.vector_store.delete_knowledge_items_for_source(doc_id)
        except Exception as _ki_err:
            logger.warning(
                "Could not delete knowledge items for %s: %s",
                doc_id, _ki_err,
            )
        if stored_path:
            try:
                stored_path.unlink()
            except OSError as error:
                raise RuntimeError(
                    "The material was removed from the course index, but its "
                    f"stored file could not be deleted: {error}"
                ) from error
        return deleted_chunks

    def reprocess_video(self, doc_id: str, course_id: str) -> Dict[str, Any]:
        """Re-run video transcription and indexing for an existing course video.

        The existing document is replaced through the regular ingestion
        workflow, which resets approval and publication so the teacher can
        review the newly extracted transcript before students access it.
        """
        document = self._get_document(doc_id)
        if document["course_id"] != course_id:
            raise PermissionError("The material does not belong to this course.")
        extension = Path(document["filename"]).suffix.lower()
        if extension not in VIDEO_EXTENSIONS:
            raise ValueError("Only video materials can be reprocessed.")
        stored_path = self._resolve_file_path(document)
        if stored_path is None:
            raise FileNotFoundError("The stored video file is unavailable.")

        index_health = self.vector_store.consistency_check()
        if not index_health["consistent"]:
            raise RuntimeError(
                "Video transcription cannot be retried while the FAISS index and "
                "SQLite metadata are inconsistent. Run the controlled index "
                "recovery workflow first."
            )

        content = stored_path.read_bytes()
        filename = document["filename"]
        self.delete_material(doc_id, course_id)
        return self.import_document(filename, content, course_id)

    def list_course_materials(self, course_id: str) -> List[Dict[str, Any]]:
        return [
            document
            for document in self.vector_store.list_documents()
            if document["course_id"] == course_id
        ]

    def list_student_courses(self, student_id: str) -> List[Dict[str, Any]]:
        return self.vector_store.list_courses_for_student(student_id)

    def _is_published(self, document: Dict[str, Any]) -> bool:
        """Return True only when a material is explicitly published.

        Publication is stored both in document metadata and the dashboard-facing
        ``course_materials`` table. Legacy documents without either record stay
        visible so existing data is not silently hidden.
        """
        metadata = document.get("metadata") or {}
        status = metadata.get("publication_status")
        if status:
            return status == "published"

        conn = sqlite3.connect(str(self.vector_store.meta_db_path), timeout=30)
        try:
            row = conn.execute(
                "SELECT publication_status FROM course_materials WHERE doc_id = ?",
                (document["doc_id"],),
            ).fetchone()
        finally:
            conn.close()
        if not row or not row[0]:
            return True
        return row[0] == "published"

    def list_student_materials(
        self, student_id: str, course_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        courses = self.list_student_courses(student_id)
        enrolled_course_ids = {course["course_id"] for course in courses}
        if course_id is not None and course_id not in enrolled_course_ids:
            return []
        allowed_course_ids = (
            {course_id} if course_id else enrolled_course_ids
        )
        return [
            document
            for document in self.vector_store.list_documents()
            if document["course_id"] in allowed_course_ids
            and document["status"] == "ready"
            and document["governance_status"] == "approved"
            and document["enabled"]
            and self._is_published(document)
            and self._resolve_file_path(document) is not None
        ]

    def read_student_pdf(self, student_id: str, doc_id: str) -> bytes:
        """Read the original file for an authorized student material (PDF alias)."""
        return self.read_student_file(student_id, doc_id)

    def read_student_file(self, student_id: str, doc_id: str) -> bytes:
        """Read the original stored file for an authorized student material.

        Works for any supported format, not only PDF. Enforces enrollment and
        publication permissions via list_student_materials.
        """
        document = next(
            (
                item
                for item in self.list_student_materials(student_id)
                if item["doc_id"] == doc_id
            ),
            None,
        )
        if not document:
            raise PermissionError(
                "This material is not available to the current student."
            )
        path = self._resolve_file_path(document)
        if path is None:
            raise FileNotFoundError(
                f"The original file for {document['filename']} is unavailable."
            )
        return path.read_bytes()

    def render_student_pdf_page(
        self, student_id: str, doc_id: str, page_number: int, scale: float = 1.5
    ) -> bytes:
        content = self.read_student_pdf(student_id, doc_id)
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            if page_number < 1 or page_number > len(pdf):
                raise ValueError(
                    f"Page must be between 1 and {len(pdf)}."
                )
            page = pdf.load_page(page_number - 1)
            return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes(
                "png"
            )

    def _get_document(self, doc_id: str) -> Dict[str, Any]:
        return next(
            (
                document
                for document in self.vector_store.list_documents()
                if document["doc_id"] == doc_id
            ),
            None,
        ) or self._raise_missing_document(doc_id)

    @staticmethod
    def _raise_missing_document(doc_id: str) -> Any:
        raise ValueError(f"Unknown document: {doc_id}")
