"""Preliminary student learning assessment and diagnostic reporting.

This package implements a small, resource-efficient prototype:

- ``concept_map_service``  - teacher-defined course concept map (storage).
- ``evidence_collector``   - gathers existing student evidence (no new data).
- ``diagnostic_service``   - hybrid rules + optional LLM diagnostic reports.

The output is an ADVISORY, preliminary report for teacher review. It does not
train, fine-tune, or modify any model, and it never invents student evidence.
"""

from src.assessment.concept_map_service import (
    ensure_concept_map_tables,
    list_concepts,
    set_concept,
    delete_concept,
)
from src.assessment.evidence_collector import collect_student_evidence
from src.assessment.diagnostic_service import (
    DiagnosticService,
    STATUSES,
    ensure_diagnostic_tables,
    save_report,
    list_reports,
    get_report,
    set_teacher_review,
)

__all__ = [
    "ensure_concept_map_tables",
    "list_concepts",
    "set_concept",
    "delete_concept",
    "collect_student_evidence",
    "DiagnosticService",
    "STATUSES",
    "ensure_diagnostic_tables",
    "save_report",
    "list_reports",
    "get_report",
    "set_teacher_review",
]
