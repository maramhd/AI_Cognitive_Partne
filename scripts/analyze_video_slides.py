"""Add OCR'd PowerPoint/slide evidence to an already-indexed video.

Transcription and slide analysis are deliberately separate: Whisper uses a lot
of RAM, and a vision LLM uses ~2 GB more. This pass only runs frame extraction
+ Tesseract OCR + E5 embedding, so it can be run after transcription without
re-transcribing the lecture.

Run from the project root:

    python scripts/analyze_video_slides.py <doc_id>
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.config import data_dir, production_faiss_path, vector_metadata_db  # noqa: E402
from src.document_processing.doc_processor import DocumentChunk  # noqa: E402
from src.embeddings.embedding_generator import EmbeddingGenerator  # noqa: E402
from src.image_processing.ocr_processor import OCRProcessor  # noqa: E402
from src.vector_database.faiss_vector_db import FAISSVectorStore  # noqa: E402
from src.video_processing.video_processor import VideoProcessor  # noqa: E402


def _log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def _existing_document(store: FAISSVectorStore, doc_id: str) -> Dict[str, Any]:
    return next(
        (item for item in store.list_documents() if item["doc_id"] == doc_id),
        None,
    ) or {}


def _resolve_stored_file(document: Dict[str, Any]) -> Path | None:
    relative = (document.get("metadata") or {}).get("stored_file")
    if not relative:
        return None
    path = (Path(data_dir()) / relative).resolve()
    try:
        path.relative_to(Path(data_dir()).resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doc_id")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild existing slide chunks (e.g. to add vision descriptions)",
    )
    parser.add_argument(
        "--embed-only",
        action="store_true",
        help="Index a previously extracted chunk cache instead of re-analyzing frames",
    )
    args = parser.parse_args()

    cache_path = Path(data_dir()) / "cache" / f"slide_chunks_{args.doc_id[:12]}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    store = FAISSVectorStore(
        index_path=production_faiss_path(),
        meta_db_path=vector_metadata_db(),
        embedding_dim=384,
    )
    document = _existing_document(store, args.doc_id)
    if not document:
        _log(f"ERROR: unknown document {args.doc_id}")
        return 1
    video_path = _resolve_stored_file(document)
    if video_path is None:
        _log("ERROR: stored video file is unavailable")
        return 1

    existing = store.get_chunks_for_document(args.doc_id)
    slide_chunks = [
        chunk for chunk in existing
        if (chunk.get("metadata") or {}).get("source_type_detail")
        == "video_frame_analysis"
    ]
    if slide_chunks and not args.refresh:
        _log("Slide chunks already exist; use --refresh to rebuild them.")
        return 0
    if args.refresh and slide_chunks:
        for chunk in slide_chunks:
            store.delete_chunk(chunk["id"])
        _log(f"Removed {len(slide_chunks)} old slide chunk(s).")
        existing = store.get_chunks_for_document(args.doc_id)

    processor = VideoProcessor()
    if args.embed_only:
        if not cache_path.exists():
            _log(f"ERROR: no cached slide chunks at {cache_path}")
            return 1
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        new_chunks = [
            DocumentChunk(
                content=item["content"],
                source_file=item["source_file"],
                source_type=item["source_type"],
                page_number=item.get("page_number"),
                chunk_index=item.get("chunk_index", 0),
                metadata=item.get("metadata") or {},
            )
            for item in cached
        ]
        _log(f"Loaded {len(new_chunks)} cached slide chunk(s).")
        duration = None
    else:
        duration = processor._get_video_duration(str(video_path))
        if not duration or duration <= 0:
            _log("ERROR: could not determine video duration")
            return 1

    if not args.embed_only:
      with tempfile.TemporaryDirectory(prefix="acp_slides_") as frames_dir:
        frames = processor._extract_frames(str(video_path), frames_dir, duration)
        _log(f"Extracted {len(frames)} frame(s) from {int(duration)}s video")

        ocr = OCRProcessor()
        new_chunks: List[DocumentChunk] = []
        for timestamp, frame_path in frames:
            try:
                chunk = ocr.process_image(frame_path)[0]
            except Exception as exc:
                _log(f"  frame at {timestamp:.0f}s failed: {exc}")
                continue
            meta = dict(chunk.metadata or {})
            ocr_text = str(meta.get("ocr_text") or "").strip()
            description = str(meta.get("visual_description") or "").strip()
            text = "\n".join(item for item in (ocr_text, description) if item)
            if not text:
                continue
            display = processor._format_timestamp(timestamp)
            new_chunks.append(DocumentChunk(
                content=(
                    f"[Video: {video_path.name}] [Time {display}]\n{text}"
                ),
                source_file=video_path.name,
                source_type="video",
                page_number=None,
                chunk_index=len(existing) + len(new_chunks),
                metadata={
                    "video_timestamp_start": timestamp,
                    "video_timestamp_end": timestamp,
                    "timestamp_display": display,
                    "transcript_text": text,
                    "ocr_text": ocr_text or None,
                    "visual_description": description or None,
                    "source_type_detail": "video_frame_analysis",
                    "evidence_origin": "video_frame_analysis",
                    "media_type": "video",
                },
            ))
            _log(f"  {display}: {len(text)} char(s)")

    if not new_chunks:
        _log("No slide text found in frames.")
        return 1

    # Persist the expensive extraction before loading E5: if the machine runs
    # out of RAM during embedding, --embed-only can finish without re-doing
    # vision analysis.
    cache_path.write_text(
        json.dumps([
            {
                "content": chunk.content,
                "source_file": chunk.source_file,
                "source_type": chunk.source_type,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "metadata": chunk.metadata,
            }
            for chunk in new_chunks
        ], ensure_ascii=False),
        encoding="utf-8",
    )
    _log(f"Cached extraction at {cache_path}")

    embedding_generator = EmbeddingGenerator()
    model = embedding_generator.get_model_name()
    embedded = embedding_generator.generate_embeddings(new_chunks)
    store.insert_embeddings(
        embedded,
        doc_id=args.doc_id,
        source_file=video_path.name,
        source_type="video",
        embedding_model=model,
        course_id=document["course_id"],
    )

    total_chunks = len(existing) + len(new_chunks)
    metadata = dict(document.get("metadata") or {})
    metadata.update({
        "processing_status": "ready",
        "chunk_count": total_chunks,
        "slide_chunk_count": len(new_chunks),
        "embedding_model": model,
        "embedding_dimension": embedding_generator.get_embedding_dimension(),
    })
    store.update_document_metadata(args.doc_id, metadata)
    store.update_document_status(args.doc_id, "ready")
    try:
        conn = sqlite3.connect(str(store.meta_db_path), timeout=30)
        try:
            conn.execute(
                "UPDATE course_materials SET chunk_count = ?, status = 'ready' "
                "WHERE doc_id = ?",
                (total_chunks, args.doc_id),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        _log(f"course_materials sync skipped: {exc}")

    _log(f"Done: added {len(new_chunks)} slide chunk(s), {total_chunks} total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
