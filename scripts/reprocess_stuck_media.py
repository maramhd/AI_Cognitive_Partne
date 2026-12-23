"""Re-run transcription/indexing for a course media item stuck in processing.

The Streamlit UI performs ingestion synchronously. If the page is refreshed or
the server is restarted mid-transcription, the database row can remain in
``processing`` forever with no chunks. This script reuses the normal teacher
workflow (``CourseMaterialService.reprocess_video``) in a standalone process so
a long lecture is not tied to a browser session.

Run from the project root:

    .venv\\Scripts\\python.exe scripts/reprocess_stuck_media.py <doc_id>
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.config import data_dir, production_faiss_path, vector_metadata_db  # noqa: E402
from src.courses.course_material_service import CourseMaterialService  # noqa: E402
from src.document_processing.unified_processor import UnifiedDocumentProcessor  # noqa: E402
from src.embeddings.embedding_generator import EmbeddingGenerator  # noqa: E402
from src.vector_database.faiss_vector_db import FAISSVectorStore  # noqa: E402


class _LazyEmbeddingGenerator:
    """Load E5 only when embeddings are actually generated.

    Whisper + OCR + E5 at once can exceed an 8 GB machine, so the heavy model
    is deferred until after transcription finishes.
    """

    def __init__(self) -> None:
        self._impl = None

    def _get(self):
        if self._impl is None:
            self._impl = EmbeddingGenerator()
        return self._impl

    def __getattr__(self, name):
        return getattr(self._get(), name)


def _log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def build_service() -> CourseMaterialService:
    vector_db = FAISSVectorStore(
        index_path=production_faiss_path(),
        meta_db_path=vector_metadata_db(),
        embedding_dim=384,
    )
    return CourseMaterialService(
        vector_store=vector_db,
        embedding_generator=_LazyEmbeddingGenerator(),
        data_dir=str(data_dir()),
        document_processor=UnifiedDocumentProcessor(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doc_id", help="Document id of the stuck media item")
    parser.add_argument(
        "--course-id",
        help="Course id (auto-detected from the document when omitted)",
    )
    args = parser.parse_args()

    service = build_service()
    document = next(
        (
            item
            for item in service.vector_store.list_documents()
            if item["doc_id"] == args.doc_id
        ),
        None,
    )
    if document is None:
        _log(f"ERROR: unknown document {args.doc_id}")
        return 1

    course_id = args.course_id or document["course_id"]
    _log(
        f"Reprocessing {document['filename']} in {course_id} "
        f"(status={document.get('status')}, chunks={document.get('chunk_count', 0)})"
    )
    started = time.monotonic()
    try:
        result: Dict[str, Any] = service.reprocess_video(args.doc_id, course_id)
    except Exception:
        traceback.print_exc()
        return 1

    elapsed = int(time.monotonic() - started)
    new_doc = result.get("document") or {}
    _log(
        f"Finished in {elapsed}s: status={result.get('status')} "
        f"doc_id={new_doc.get('doc_id')} chunks={new_doc.get('chunk_count', 0)}"
    )
    _log(result.get("message", ""))
    return 0 if result.get("status") == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
