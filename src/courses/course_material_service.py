"""Course-scoped document processing, governance, and student access."""

import hashlib
import json
import logging
import mmap
import os
import shutil
import sqlite3
import tempfile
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
from src.courses.processing_states import stage_label

# Canonical set of file extensions accepted for course-material uploads.
# Kept here so both the service (validation) and UI pages (display/tooltips)
# share a single source of truth.
_MATERIAL_UPLOAD_TYPES: frozenset[str] = frozenset(
    {
        ".pdf", ".txt", ".md", ".docx", ".pptx", ".xlsx", ".csv",
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff",
    }
    | VIDEO_EXTENSIONS
    | AUDIO_EXTENSIONS
)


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

    def rename_material(
        self, doc_id: str, course_id: str, new_filename: str
    ) -> Dict[str, Any]:
        """Rename the stored source and keep citations and metadata in sync."""
        document = self._get_document(doc_id)
        if document["course_id"] != course_id:
            raise PermissionError("The material does not belong to this course.")
        stored_path = self._resolve_file_path(document)
        if not stored_path:
            raise FileNotFoundError("The stored material file is unavailable.")

        safe_name = sanitize_filename(new_filename)
        old_name = str(document["filename"])
        if Path(safe_name).suffix.lower() != Path(old_name).suffix.lower():
            raise ValueError("Renaming cannot change the material file extension.")
        if os.path.normcase(safe_name) == os.path.normcase(old_name):
            return document

        destination = (stored_path.parent / safe_name).resolve()
        try:
            destination.relative_to(self.data_dir)
        except ValueError as error:
            raise ValueError("Material storage path escaped the data directory.") from error
        if destination.exists():
            raise FileExistsError("A file with that name already exists.")

        metadata = dict(document.get("metadata") or {})
        metadata.update(
            {
                "stored_file": destination.relative_to(self.data_dir).as_posix(),
                "original_filename": safe_name,
            }
        )
        os.replace(stored_path, destination)
        try:
            self.vector_store.rename_document_record(doc_id, safe_name, metadata)
        except Exception as error:
            try:
                os.replace(destination, stored_path)
            except OSError as rollback_error:
                logger.exception(
                    "Could not roll back file rename for material %s", doc_id
                )
                raise RuntimeError(
                    "The metadata update failed and the file could not be restored. "
                    "Contact an administrator before changing this material again."
                ) from rollback_error
            raise RuntimeError(
                f"Could not update material metadata; the original filename was restored: {error}"
            ) from error
        return self._get_document(doc_id)

    def replace_material(
        self, doc_id: str, course_id: str, filename: str, content: bytes
    ) -> Dict[str, Any]:
        """Process a new version before archiving the existing material."""
        original = self._get_document(doc_id)
        if original["course_id"] != course_id:
            raise PermissionError("The material does not belong to this course.")

        db_path = str(self.vector_store.meta_db_path)

        # Keep a version trail across replacements: seed the original with a
        # first row when it predates version recording, then append the new
        # file to the same lineage.
        from src.courses.material_version_service import (
            list_material_versions,
            record_material_version,
            resolve_lineage_id,
        )

        lineage_id = resolve_lineage_id(db_path, doc_id)
        try:
            if not list_material_versions(db_path, doc_id, course_id=course_id):
                record_material_version(
                    db_path=db_path,
                    doc_id=doc_id,
                    filename=str(original.get("filename") or ""),
                    file_hash=str(original.get("file_hash") or ""),
                    changelog=(
                        "Initial upload (recorded when a replacement "
                        "was uploaded)"
                    ),
                    course_id=course_id,
                    lineage_id=lineage_id,
                )
        except Exception as _mv_err:
            logger.warning(
                "Could not seed material version history for %s: %s",
                doc_id, _mv_err,
            )

        result = self.import_document(
            filename,
            content,
            course_id,
            version_lineage_id=lineage_id,
            version_changelog=(
                f"Replaced {original.get('filename')} "
                f"(previous document {doc_id})"
            ),
        )
        if result["status"] != "ready":
            raise ValueError(
                "The replacement was not newly processed successfully. "
                "The existing material was left unchanged."
            )
        replacement = result["document"]
        if replacement["doc_id"] == doc_id:
            raise ValueError("The replacement is identical to the existing material.")

        from src.courses.course_structure_service import (
            ensure_course_structure_tables,
        )

        ensure_course_structure_tables(db_path)
        conn = sqlite3.connect(db_path, timeout=30)
        try:
            conn.execute("BEGIN IMMEDIATE")
            placement = conn.execute(
                """SELECT unit_id, lesson_id, concept_id, display_name
                   FROM course_material_links
                   WHERE doc_id = ? AND course_id = ?""",
                (doc_id, course_id),
            ).fetchone()
            if placement:
                conn.execute(
                    """INSERT OR REPLACE INTO course_material_links
                       (doc_id, course_id, unit_id, lesson_id, concept_id,
                        display_name, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        replacement["doc_id"],
                        course_id,
                        placement[0],
                        placement[1],
                        placement[2],
                        (
                            replacement["filename"]
                            if placement[3] == original["filename"]
                            else placement[3]
                        ),
                        datetime.now().isoformat(timespec="seconds"),
                    ),
                )

            old_metadata = dict(original.get("metadata") or {})
            old_metadata["superseded_by"] = replacement["doc_id"]
            old_metadata["superseded_at"] = datetime.now().isoformat(
                timespec="seconds"
            )
            conn.execute(
                "UPDATE documents SET metadata = ? WHERE doc_id = ?",
                (json.dumps(old_metadata, ensure_ascii=False), doc_id),
            )
            conn.execute(
                """UPDATE source_status
                   SET enabled = 0, governance_status = 'archived', updated_at = ?
                   WHERE doc_id = ?""",
                (datetime.now().isoformat(timespec="seconds"), doc_id),
            )
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            if "course_materials" in tables:
                conn.execute(
                    """UPDATE course_materials
                       SET governance_status = 'archived',
                           publication_status = 'archived'
                       WHERE doc_id = ? AND course_id = ?""",
                    (doc_id, course_id),
                )
            conn.commit()
        except Exception as error:
            conn.rollback()
            raise RuntimeError(
                "The replacement was processed, but the previous material was "
                f"left unchanged: {error}"
            ) from error
        finally:
            conn.close()

        # Carry the УМК classification of the archived version onto the new
        # file so a replacement does not silently lose its category/topic.
        try:
            original_metadata = dict(original.get("metadata") or {})
            carried = {
                key: original_metadata[key]
                for key in (
                    "material_category",
                    "material_session_type",
                    "topic",
                    "description",
                )
                if key in original_metadata
            }
            if carried:
                self.vector_store.update_document_metadata(
                    replacement["doc_id"], carried
                )
                fresh = self._get_document(replacement["doc_id"])
                self._upsert_course_material_row(
                    doc_id=fresh["doc_id"],
                    course_id=fresh["course_id"],
                    filename=fresh["filename"],
                    file_hash=fresh["file_hash"],
                    file_size=fresh.get("file_size", 0),
                    source_type=fresh.get("source_type", "document"),
                    total_pages=fresh.get("total_pages", 0),
                    status=fresh.get("status", "ready"),
                    governance_status=fresh.get(
                        "governance_status", "pending_review"
                    ),
                    publication_status=fresh.get("metadata", {}).get(
                        "publication_status", "draft"
                    ),
                    chunk_count=fresh.get("chunk_count", 0),
                    metadata=fresh.get("metadata", {}),
                )
        except Exception as _carry_err:
            logger.warning(
                "Could not carry the material classification to %s: %s",
                replacement["doc_id"], _carry_err,
            )

        return {
            "status": "replaced",
            "document": self._get_document(replacement["doc_id"]),
            "archived_document": self._get_document(doc_id),
        }

    def _record_processing_stage(
        self, doc_id: str, stage: str, detail: Optional[str] = None
    ) -> None:
        """Append a timestamped processing stage to document metadata.

        Additive, best-effort metadata used by the teacher UI to show upload
        progress and to pinpoint failures. It never changes document status,
        approval, or publication state, and never raises.
        """
        try:
            now = datetime.now().isoformat(timespec="seconds")
            document = self._get_document(doc_id)
            metadata = dict(document.get("metadata") or {})
            history = list(metadata.get("processing_stages") or [])
            entry: Dict[str, Any] = {"stage": stage, "label": stage_label(stage), "at": now}
            if detail:
                entry["detail"] = str(detail)
            history.append(entry)
            self.vector_store.update_document_metadata(
                doc_id,
                {
                    "processing_stage": stage,
                    "processing_stage_label": stage_label(stage),
                    "processing_stages": history,
                },
            )
        except Exception as stage_error:
            logger.debug(
                "Could not record processing stage %s for %s: %s",
                stage, doc_id, stage_error,
            )

    def import_document(
        self,
        filename: str,
        content: bytes,
        course_id: str,
        *,
        version_lineage_id: Optional[str] = None,
        version_changelog: Optional[str] = None,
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
        if ext not in _MATERIAL_UPLOAD_TYPES:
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
                metadata=document_metadata,
            )
        except Exception as _cm_err:
            logger.warning(
                "Could not insert course_materials row for %s: %s",
                filename, _cm_err,
            )

        is_media = ext in VIDEO_EXTENSIONS or ext in AUDIO_EXTENSIONS
        self._record_processing_stage(
            doc_id, "uploaded", detail=f"{filename} received ({len(content)} bytes)"
        )
        self._record_processing_stage(
            doc_id,
            "extracting_audio" if is_media else "processing",
            detail=(
                "Audio extraction and transcription run in this step."
                if is_media
                else "Text extraction and chunking."
            ),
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

            if is_media:
                transcribed = sum(
                    1
                    for c in all_chunks
                    if (c.metadata or {}).get("transcription_available")
                    or bool((c.content or "").strip())
                    and (c.metadata or {}).get("evidence_origin")
                    not in {"duration_unavailable", "no_speech_detected", "metadata_only"}
                )
                self._record_processing_stage(
                    doc_id,
                    "transcribing",
                    detail=(
                        f"{transcribed} timestamped transcript segment(s) indexed."
                        if transcribed
                        else "No transcript extracted (FFmpeg/faster-whisper unavailable "
                        "or no speech detected); metadata-only chunks stored."
                    ),
                )

            self._record_processing_stage(
                doc_id,
                "indexing",
                detail=f"Embedding and indexing {len(all_chunks)} chunk(s).",
            )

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
                        metadata=json.dumps(chunk.metadata) if hasattr(chunk, "metadata") and isinstance(chunk.metadata, dict) else None,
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
            self._record_processing_stage(
                doc_id,
                "completed",
                detail=f"{len(all_chunks)} chunk(s) ready for retrieval.",
            )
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
                    metadata=document.get("metadata", {}),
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
            # Per-material file version (additive audit trail; never blocking).
            try:
                from src.courses.material_version_service import (
                    record_material_version,
                )

                record_material_version(
                    db_path=str(self.vector_store.meta_db_path),
                    doc_id=doc_id,
                    filename=filename,
                    file_hash=file_hash,
                    changelog=version_changelog or "Initial upload",
                    course_id=course_id,
                    lineage_id=version_lineage_id,
                )
            except Exception as _mv_err:
                logger.warning(
                    "Could not record material version for %s: %s",
                    filename, _mv_err,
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
            self._record_processing_stage(
                doc_id, "failed", detail=str(error)
            )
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
                    metadata=document.get("metadata", {}),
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

    def move_material(
        self, doc_id: str, source_course_id: str, target_course_id: str
    ) -> Dict[str, Any]:
        """Move an already-ingested material to another course.

        Extraction results are preserved: FAISS vectors, chunk rows, metadata,
        chunks, approval state and stored file are untouched. Only the course
        ownership columns are updated, so the material keeps its chunks and
        appears in the target course exactly as it was reviewed.
        """
        document = self._get_document(doc_id)
        if document["course_id"] != source_course_id:
            raise PermissionError("The material does not belong to the source course.")
        if source_course_id == target_course_id:
            raise ValueError("The material is already in this course.")
        if not self.vector_store.get_course(target_course_id):
            raise ValueError(f"Unknown target course: {target_course_id}")

        metadata = dict(document.get("metadata") or {})
        doc_models = {
            metadata.get("embedding_model"),
            *(chunk.get("embedding_model")
              for chunk in self.vector_store.get_chunks_for_document(doc_id)),
        }
        doc_models.discard(None)
        target_models = {
            model for model in self.vector_store.get_embedding_models(target_course_id)
            if model
        }
        if target_models and any(model not in target_models for model in doc_models):
            raise RuntimeError(
                "This material uses an embedding model incompatible with the "
                "target course. Reprocess it before moving."
            )

        now = datetime.now().isoformat(timespec="seconds")
        db_path = str(self.vector_store.meta_db_path)
        from src.courses.course_structure_service import ensure_course_structure_tables
        ensure_course_structure_tables(db_path)
        conn = sqlite3.connect(db_path, timeout=30)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE documents SET course_id = ? WHERE doc_id = ?",
                (target_course_id, doc_id),
            )
            conn.execute(
                "UPDATE chunks SET course_id = ? WHERE doc_id = ?",
                (target_course_id, doc_id),
            )
            conn.execute(
                "UPDATE images SET course_id = ? WHERE doc_id = ?",
                (target_course_id, doc_id),
            )
            conn.execute(
                "UPDATE source_status SET course_id = ?, updated_at = ? WHERE doc_id = ?",
                (target_course_id, now, doc_id),
            )
            conn.execute(
                """UPDATE knowledge_items SET course_id = ?
                   WHERE source_id = ? OR original_file_id = ?""",
                (target_course_id, doc_id, doc_id),
            )
            conn.execute(
                "DELETE FROM course_material_links WHERE doc_id = ? AND course_id = ?",
                (doc_id, source_course_id),
            )
            conn.execute(
                """UPDATE course_materials SET course_id = ?,
                       governance_status = 'pending_review',
                       publication_status = 'draft'
                   WHERE doc_id = ?""",
                (target_course_id, doc_id),
            )
            conn.commit()
        except Exception as error:
            conn.rollback()
            raise RuntimeError(f"Could not move the material: {error}") from error
        finally:
            conn.close()

        # Chunk metadata carries the course id for retrieval filters.
        for chunk in self.vector_store.get_chunks_for_document(doc_id):
            chunk_meta = dict(chunk.get("metadata") or {})
            chunk_meta["course_id"] = target_course_id
            conn = sqlite3.connect(db_path, timeout=30)
            try:
                conn.execute(
                    "UPDATE chunks SET metadata = ? WHERE chunk_id = ?",
                    (json.dumps(chunk_meta, ensure_ascii=False), chunk["id"]),
                )
                conn.commit()
            finally:
                conn.close()

        # A moved source must be reviewed again before students can see it.
        self.vector_store.set_governance_status(doc_id, "pending_review")
        self.vector_store.set_source_enabled(doc_id, False)
        metadata["publication_status"] = "draft"
        metadata["moved_from_course"] = source_course_id
        metadata["moved_at"] = now
        self.vector_store.update_document_metadata(doc_id, metadata)
        logger.info(
            "Moved material %s from %s to %s", doc_id, source_course_id, target_course_id
        )
        return self._get_document(doc_id)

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
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Insert or update a row in the course_materials table.

        Keeps the dashboard-facing course_materials table in sync with the
        FAISS document registry. Safe: no data loss — the УМК classification
        (``topic``/``description``) and the stored metadata are preserved
        when the caller does not supply them, so approving or publishing a
        classified material never wipes its classification.
        """
        conn = sqlite3.connect(str(self.vector_store.meta_db_path), timeout=30)
        try:
            # Column sets differ between schema creation paths (app.py and
            # demo_db_manager add topic/description; faiss_vector_db does
            # not), so only write the columns that actually exist.
            available = {
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(course_materials)"
                ).fetchall()
            }
            if metadata is None:
                existing = None
                if {"topic", "description", "metadata"} <= available:
                    existing = conn.execute(
                        "SELECT topic, description, metadata "
                        "FROM course_materials WHERE doc_id = ?",
                        (doc_id,),
                    ).fetchone()
                topic = existing[0] if existing else None
                description = existing[1] if existing else None
                stored_metadata = existing[2] if existing else "{}"
            else:
                topic = str(metadata.get("topic") or "") or None
                description = str(metadata.get("description") or "") or None
                stored_metadata = json.dumps(metadata, ensure_ascii=False)

            columns = [
                "doc_id",
                "course_id",
                "filename",
                "file_hash",
                "file_size",
                "source_type",
                "total_pages",
                "uploaded_at",
                "status",
                "governance_status",
                "publication_status",
                "chunk_count",
            ]
            values: List[Any] = [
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
            ]
            for column, value in (
                ("topic", topic),
                ("description", description),
                ("metadata", stored_metadata or "{}"),
            ):
                if column in available:
                    columns.append(column)
                    values.append(value)
            placeholders = ", ".join("?" for _ in columns)
            conn.execute(
                f"INSERT OR REPLACE INTO course_materials "
                f"({', '.join(columns)}) VALUES ({placeholders})",
                values,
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
                metadata=document.get("metadata", {}),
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
                metadata=document.get("metadata", {}),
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
        # Re-read so the mirrored metadata carries the new publication state.
        document = self._get_document(doc_id)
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
                metadata=document.get("metadata", {}),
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
        # Re-read so the mirrored metadata carries the new publication state.
        document = self._get_document(doc_id)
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
                metadata=document.get("metadata", {}),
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
        image_records = [
            image for image in self.vector_store.list_images(course_id)
            if image.get("doc_id") == doc_id
        ]
        for image in image_records:
            self.vector_store.delete_image(image["image_id"])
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
        try:
            from src.courses.course_structure_service import (
                ensure_course_structure_tables,
            )

            db_path = str(self.vector_store.meta_db_path)
            ensure_course_structure_tables(db_path)
            conn = sqlite3.connect(db_path, timeout=30)
            try:
                conn.execute(
                    "DELETE FROM course_material_links WHERE doc_id = ? AND course_id = ?",
                    (doc_id, course_id),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as link_error:
            raise RuntimeError(
                "The material was removed, but its course placement could not "
                f"be deleted: {link_error}"
            ) from link_error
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
        """Re-run media transcription and indexing for an existing course media file.

        Supports video and audio materials. The existing document is replaced
        through the regular ingestion workflow, which resets approval and
        publication so the teacher can review the newly extracted transcript
        before students access it.
        """
        document = self._get_document(doc_id)
        if document["course_id"] != course_id:
            raise PermissionError("The material does not belong to this course.")
        extension = Path(document["filename"]).suffix.lower()
        if extension not in (VIDEO_EXTENSIONS | AUDIO_EXTENSIONS):
            raise ValueError("Only audio and video materials can be reprocessed.")
        stored_path = self._resolve_file_path(document)
        if stored_path is None:
            raise FileNotFoundError("The stored media file is unavailable.")

        index_health = self.vector_store.consistency_check()
        if not index_health["consistent"]:
            raise RuntimeError(
                "Media transcription cannot be retried while the FAISS index and "
                "SQLite metadata are inconsistent. Run the controlled index "
                "recovery workflow first."
            )

        filename = document["filename"]
        # Large videos (~100 MB) must not be read fully into RAM: the app also
        # holds the E5 model, FAISS index and Whisper in memory. Work from a
        # temporary copy and a read-only memory map, which keeps the original
        # file deletable on Windows while avoiding a second full-size buffer.
        if stored_path.stat().st_size <= 32 * 1024 * 1024:
            content = stored_path.read_bytes()
            self.delete_material(doc_id, course_id)
            return self.import_document(filename, content, course_id)
        with tempfile.TemporaryDirectory(prefix="acp_reprocess_") as temp_dir:
            copy_path = Path(temp_dir) / filename
            shutil.copyfile(stored_path, copy_path)
            self.delete_material(doc_id, course_id)
            with copy_path.open("rb") as handle:
                content = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    return self.import_document(filename, content, course_id)
                finally:
                    content.close()

    def list_course_materials(self, course_id: str) -> List[Dict[str, Any]]:
        return [
            document
            for document in self.vector_store.list_documents()
            if document["course_id"] == course_id
        ]

    def course_material_inventory(
        self, course_id: str, course_title: str = ""
    ) -> Dict[str, Any]:
        """Build the УМК package inventory for a single course.

        Counts only materials that belong to ``course_id`` and reports every
        required content category that has no material as *missing*. Nothing
        is created or inferred here.
        """
        from src.courses.material_catalog import load_course_inventory

        documents = self.list_course_materials(course_id)
        published = {
            document["doc_id"]
            for document in documents
            if document["status"] == "ready"
            and document["governance_status"] == "approved"
            and document["enabled"]
            and self._is_published(document)
            and self._resolve_file_path(document) is not None
        }
        return load_course_inventory(
            str(self.vector_store.meta_db_path),
            course_id,
            documents,
            course_title=course_title,
            published_doc_ids=published,
        )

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
