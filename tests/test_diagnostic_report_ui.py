from ui.pages.student_diagnostic_report import (
    _is_current_diagnostic_report,
    _display_evidence_sufficiency,
    _saved_report_label,
    _status_badge_markup,
)
from ui.pages.student_learning_dashboard import (
    _display_evidence_sufficiency as _student_display_sufficiency,
)


def test_diagnostic_status_table_uses_renderable_badge_markup():
    rendered = _status_badge_markup(
        "mastered",
        {"mastered": "Mastered"},
    )

    assert "acp-badge--success" in rendered
    assert ">Mastered</span>" in rendered
    assert rendered != "None"


def test_legacy_report_is_historical_and_requires_regeneration():
    assert _is_current_diagnostic_report({"diagnostic_rules_version": 2})
    assert not _is_current_diagnostic_report({"method": "rules_only"})


def test_diagnostic_status_badge_escapes_unknown_status_label():
    rendered = _status_badge_markup("unknown", {"unknown": "<script>alert(1)</script>"})

    assert "acp-badge--outline" in rendered
    assert "&lt;script&gt;" in rendered
    assert "<script>" not in rendered


def test_saved_report_label_includes_timestamp_method_and_review_state():
    label = _saved_report_label({
        "generated_at": "2026-12-07T00:43:20.123",
        "method": "rules_only",
        "teacher_review_status": "accepted",
    })

    assert label == "2026-12-07T00:43:20 · rules_only · accepted"


def test_saved_report_sufficiency_ignores_participation_evidence():
    concept = {
        "evidence_ids": ["EV-1", "EV-2", "EV-3"],
        # A persisted legacy label may have counted all three evidence rows.
        "evidence_sufficiency": "Sufficient (3 items)",
    }
    evidence = {
        "EV-1": {"id": "EV-1", "type": "chat_question", "score": None},
        "EV-2": {"id": "EV-2", "type": "activity", "score": None},
        "EV-3": {"id": "EV-3", "type": "submission_grade", "score": 86},
    }

    assert _display_evidence_sufficiency(concept, evidence) == (
        "Limited (1 scored item)"
    )
    assert _student_display_sufficiency(concept, evidence) == (
        "Limited (1 scored item)"
    )
