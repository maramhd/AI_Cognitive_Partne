"""Human-readable media/document processing stages.

The ingestion pipeline records its current stage (and a timestamped stage
history) in document metadata so the teacher UI can show exactly where an
upload is, or where it failed. Stages are additive metadata only: they never
change document status, approval, or publication semantics.
"""

from typing import Any, Dict, List, Optional

# Canonical stage keys -> display labels.
PROCESSING_STAGE_LABELS: Dict[str, str] = {
    "uploaded": "Uploaded",
    "processing": "Processing",
    "extracting_audio": "Extracting Audio",
    "transcribing": "Transcribing",
    "indexing": "Indexing",
    "completed": "Completed",
    "failed": "Failed",
}

# Ordered pipeline used for progress display.
PROCESSING_STAGE_ORDER: List[str] = [
    "uploaded",
    "processing",
    "extracting_audio",
    "transcribing",
    "indexing",
    "completed",
]


def stage_label(stage: Optional[str]) -> str:
    """Return the display label for a stage key (falls back to the raw key)."""
    if not stage:
        return ""
    return PROCESSING_STAGE_LABELS.get(stage, str(stage).replace("_", " ").title())


def stage_index(stage: Optional[str]) -> int:
    """Return the 0-based pipeline position of a stage, or -1 when unknown."""
    if not stage:
        return -1
    try:
        return PROCESSING_STAGE_ORDER.index(stage)
    except ValueError:
        return -1


def describe_stages(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Extract stage display fields from document metadata.

    Returns ``{"stage", "label", "history"}`` where history entries are
    ``{"stage", "label", "at", "detail?"}``. Missing metadata yields empty
    values rather than invented ones.
    """
    if not isinstance(metadata, dict):
        metadata = {}
    stage = metadata.get("processing_stage")
    raw_history = metadata.get("processing_stages")
    history: List[Dict[str, Any]] = []
    if isinstance(raw_history, list):
        for entry in raw_history:
            if not isinstance(entry, dict):
                continue
            key = entry.get("stage")
            if not key:
                continue
            item: Dict[str, Any] = {
                "stage": key,
                "label": stage_label(key),
                "at": entry.get("at"),
            }
            if entry.get("detail"):
                item["detail"] = entry["detail"]
            history.append(item)
    return {
        "stage": stage or "",
        "label": stage_label(stage),
        "history": history,
    }
