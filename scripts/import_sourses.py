"""Import the files in ``sourses/`` into a course and optionally publish them.

Run from the project root:

    .venv\\Scripts\\python.exe scripts/import_sourses.py --course-id course-xxxx

The script is deliberately idempotent: already-imported files are reported as
``duplicate`` and are approved/published again instead of being re-indexed.
Files that exceed the per-type upload limit (for example a 112 MB ``.m4v``)
are skipped with a clear message instead of aborting the whole batch.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.config import data_dir, production_faiss_path, vector_metadata_db
from src.core.database import production_db_path
from src.courses.course_material_service import CourseMaterialService
from src.document_processing.unified_processor import UnifiedDocumentProcessor
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.security.security import (
    DEFAULT_MAX_VIDEO_SIZE,
    VIDEO_EXTENSIONS,
    validate_upload,
)
from src.vector_database.faiss_vector_db import FAISSVectorStore

IGNORED_SUFFIXES = {".crdownload", ".part", ".tmp"}


def _log(message: str) -> None:
    print(message, flush=True)


def _build_service() -> CourseMaterialService:
    vector_db = FAISSVectorStore(
        index_path=production_faiss_path(),
        meta_db_path=vector_metadata_db(),
        embedding_dim=384,
    )
    return CourseMaterialService(
        vector_store=vector_db,
        embedding_generator=EmbeddingGenerator(),
        data_dir=str(data_dir()),
        document_processor=UnifiedDocumentProcessor(),
    )


def import_sources(
    course_id: str,
    source_dir: Path,
    approve: bool,
    publish: bool,
) -> Dict[str, List[str]]:
    service = _build_service()
    report: Dict[str, List[str]] = {
        "imported": [],
        "duplicate": [],
        "skipped": [],
        "errors": [],
    }

    files = sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() not in IGNORED_SUFFIXES
    )
    _log(f"Course: {course_id}")
    _log(f"Source directory: {source_dir.resolve()}")
    _log(f"Found {len(files)} importable file(s)\n")

    for path in files:
        size = path.stat().st_size
        max_size = (
            DEFAULT_MAX_VIDEO_SIZE
            if path.suffix.lower() in VIDEO_EXTENSIONS
            else service.max_upload_size
        )
        valid, reason = validate_upload(path.name, size, max_size)
        if not valid:
            _log(f"SKIP  {path.name}: {reason}")
            report["skipped"].append(path.name)
            continue

        _log(f"IMPORT {path.name} ({size / (1024 * 1024):.1f} MB)")
        try:
            content = path.read_bytes()
            result: Dict[str, Any] = service.import_document(
                filename=path.name, content=content, course_id=course_id
            )
        except Exception as error:  # noqa: BLE001 - report, then continue batch
            _log(f"  ERROR: {error}")
            report["errors"].append(f"{path.name}: {error}")
            continue

        status = result.get("status", "unknown")
        document = result.get("document") or {}
        doc_id = document.get("doc_id", "")
        _log(f"  status={status} doc_id={doc_id}")

        if status == "ready":
            report["imported"].append(path.name)
        elif status in {"duplicate", "duplicate_other_course"}:
            report["duplicate"].append(path.name)
        else:
            report["skipped"].append(path.name)
            continue

        if document.get("course_id") != course_id:
            _log("  belongs to another course; left untouched")
            continue

        if approve or publish:
            try:
                service.approve(doc_id)
                _log("  approved")
            except Exception as error:  # noqa: BLE001
                _log(f"  approve warning: {error}")
        if publish:
            try:
                service.publish(doc_id)
                _log("  published")
            except Exception as error:  # noqa: BLE001
                _log(f"  publish warning: {error}")

    _log("\n=== Summary ===")
    for key in ("imported", "duplicate", "skipped", "errors"):
        _log(f"{key}: {len(report[key])}")
        for item in report[key]:
            _log(f"  - {item}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-id", required=True)
    parser.add_argument(
        "--source-dir",
        default=str(_PROJECT_ROOT / "sourses"),
        help="Directory containing the source files (default: ./sourses)",
    )
    parser.add_argument(
        "--no-approve", action="store_true", help="Do not approve imported materials"
    )
    parser.add_argument(
        "--no-publish", action="store_true", help="Do not publish imported materials"
    )
    args = parser.parse_args()

    _log(f"Production DB: {production_db_path()}")
    try:
        import_sources(
            course_id=args.course_id,
            source_dir=Path(args.source_dir),
            approve=not args.no_approve,
            publish=not args.no_publish,
        )
    except Exception:  # noqa: BLE001 - keep a record of fatal failures
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
