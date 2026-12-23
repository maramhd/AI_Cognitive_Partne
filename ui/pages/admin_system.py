"""Admin System Status screen.

Shows database and vector index health, configuration, and demo mode controls.
Read-only oversight for the administrator, plus a restricted index-integrity
diagnostic and controlled recovery workflow for the FAISS/SQLite vector store.
"""

import streamlit as st
from pathlib import Path
from typing import Any, Dict, Optional

from ui.components import (
    badge,
    button,
    caption,
    card,
    heading,
    inject_design_system,
    notice,
    page_container,
    page_close,
    section,
    section_close,
    subheading,
    table,
)
from ui.navigation import (
    is_demo_mode,
    require_role,
)


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from src.core.config import production_db_path
    return production_db_path()


def _get_faiss_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_FAISS_PATH
        return str(DEMO_FAISS_PATH)
    from src.core.config import production_faiss_path
    return production_faiss_path()


def _file_info(path_str: str) -> dict:
    from pathlib import Path
    p = Path(path_str)
    if p.exists():
        return {"exists": True, "size_bytes": p.stat().st_size}
    return {"exists": False, "size_bytes": 0}


def _render_index_integrity(pipeline) -> None:
    """Administrator-only FAISS/SQLite integrity diagnostic and recovery."""
    subheading("Vector Index Integrity")

    vector_store = pipeline.get("vector_db") if pipeline else None
    embedding_generator = pipeline.get("embedding_generator") if pipeline else None
    db_path = _get_db_path()
    faiss_path = _get_faiss_path()

    c1, c2 = st.columns(2)
    with c1:
        with card():
            st.markdown(
                f"<div style='font-weight:600;color:var(--acp-text);'>Database</div>"
                f"<div style='font-size:0.8125rem;color:var(--acp-text-secondary);'>{db_path}</div>",
                unsafe_allow_html=True,
            )
    with c2:
        with card():
            st.markdown(
                f"<div style='font-weight:600;color:var(--acp-text);'>FAISS Vector Index</div>"
                f"<div style='font-size:0.8125rem;color:var(--acp-text-secondary);'>{faiss_path}</div>",
                unsafe_allow_html=True,
            )

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    if vector_store is None or embedding_generator is None:
        notice(
            "Backend pipeline is not initialized. Open a course or AI page first "
            "to load the vector store, then return here.",
            variant="warning",
        )
        return

    # Run the diagnostic.
    if "index_integrity_report" not in st.session_state:
        st.session_state["index_integrity_report"] = None

    col_run, col_recover = st.columns(2)
    with col_run:
        if button("Run Integrity Diagnostic", key="admin_run_diagnostic", variant="secondary"):
            try:
                report = vector_store.diagnose_integrity()
                st.session_state["index_integrity_report"] = report
                st.session_state["index_recovery_result"] = None
                st.rerun()
            except Exception as e:
                st.error(f"Diagnostic failed: {e}")
    with col_recover:
        recovery_disabled = (
            st.session_state["index_integrity_report"] is None
            or not st.session_state["index_integrity_report"].get("missing_vectors", 0)
        )
        if button(
            "Run Controlled Recovery",
            key="admin_run_recovery",
            variant="primary",
            disabled=recovery_disabled,
            help="Only available when missing vectors are detected. "
            "Orphaned vectors are reported but never automatically deleted.",
        ):
            try:
                result = vector_store.recover_index(embedding_generator)
                st.session_state["index_recovery_result"] = result
                st.session_state["index_integrity_report"] = vector_store.diagnose_integrity()
                st.rerun()
            except Exception as e:
                st.error(f"Recovery failed: {e}")

    report = st.session_state.get("index_integrity_report")
    if not report:
        notice(
            "No diagnostic has been run yet. Click 'Run Integrity Diagnostic' to "
            "inspect the FAISS/SQLite consistency.",
            variant="info",
        )
        return

    # --- Diagnostic results ---
    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    subheading("Diagnostic Results")

    consistent = report.get("consistent", False)
    status_variant = "success" if consistent else "critical"
    status_pill = (
        "CONSISTENT" if consistent else "INCONSISTENT — ingestion is blocked"
    )
    badge(status_pill, variant=status_variant)
    st.caption(f"Last validation: {report.get('last_validation_status', 'not_run')}")

    rows = [
        ["SQLite chunks", str(report.get("sqlite_chunk_count", 0))],
        ["FAISS vectors", str(report.get("faiss_vector_count", 0))],
        ["Missing vectors (chunk exists, vector lost)", str(report.get("missing_vectors", 0))],
        ["Orphaned vectors (vector exists, chunk lost)", str(report.get("orphaned_vectors", 0))],
        ["Duplicate identifiers", str(len(report.get("duplicate_identifiers", [])))],
        ["Invalid identifiers", str(len(report.get("invalid_identifiers", [])))],
        ["Embedding model", str(report.get("embedding_model_identifier", "—"))],
        ["Expected dimension", str(report.get("expected_embedding_dimension", "—"))],
        ["Dimension mismatch", "Yes" if report.get("dimension_mismatch") else "No"],
        ["Index/model incompatible", "Yes" if report.get("index_model_incompatible") else "No"],
        ["Index file", str(report.get("index_file_location", "—"))],
        ["Database file", str(report.get("database_file_location", "—"))],
    ]
    table(["Metric", "Value"], rows)

    # Affected documents / courses.
    affected_docs = report.get("affected_documents", [])
    affected_courses = report.get("affected_courses", [])
    if affected_docs:
        st.markdown("**Affected documents:**")
        st.write(", ".join(affected_docs))
    if affected_courses:
        st.markdown("**Affected courses:**")
        st.write(", ".join(affected_courses))

    # Missing chunk detail (with source-availability).
    missing = report.get("missing_chunk_details", [])
    if missing:
        st.markdown("**Missing-vector chunk details:**")
        mrows = [
            {
                "chunk": m.get("chunk_id", ""),
                "doc": m.get("doc_id", ""),
                "course": m.get("course_id", ""),
                "source_available": "Yes" if m.get("has_content") else "No",
            }
            for m in missing[:20]
        ]
        if mrows:
            table(
                ["Chunk ID", "Document", "Course", "Source text available"],
                [
                    [r["chunk"], r["doc"], r["course"], r["source_available"]]
                    for r in mrows
                ],
            )

    # Orphaned vectors: reported, never auto-deleted.
    orphans = report.get("orphan_chunk_details", [])
    if orphans:
        st.markdown("**Orphaned vectors (detected, not deleted):**")
        st.caption(
            "Orphaned vectors are reported for administrator review. They are "
            "never automatically deleted to avoid silently discarding content."
        )
        st.write(f"{len(orphans)} orphaned vector row id(s): "
                 + ", ".join(str(o.get("row_id")) for o in orphans[:20]))

    # Ingestion block notice.
    if not consistent:
        notice(
            "Material ingestion is blocked while the index is inconsistent. "
            "Run Controlled Recovery to restore missing vectors, or restore "
            "from a verified backup. Orphaned vectors require manual review.",
            variant="critical",
        )
    else:
        notice(
            "The FAISS index and SQLite chunk metadata are consistent. "
            "Material ingestion is unblocked.",
            variant="success",
        )

    # --- Recovery result ---
    result = st.session_state.get("index_recovery_result")
    if result:
        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
        subheading("Recovery Result")
        rrows = [
            ["Vectors recovered", str(result.get("recovered_vectors", 0))],
            ["Consistent after recovery", "Yes" if result.get("consistent_after_recovery") else "No"] ,
            ["Missing vectors remaining", str(result.get("missing_vectors_remaining", 0))],
            ["Orphaned vectors remaining", str(result.get("orphaned_vectors_remaining", 0))],
            ["Orphaned vectors deleted", str(result.get("orphaned_vectors_deleted", 0))],
            ["Embedding model used", str(result.get("embedding_model_used", "—"))],
            ["Errors", str(len(result.get("errors", [])))],
        ]
        table(["Metric", "Value"], rrows)
        if result.get("errors"):
            st.markdown("**Recovery errors:**")
            for err in result["errors"]:
                st.error(err)
        if result.get("skipped_vectors"):
            st.markdown("**Skipped vectors (not recovered):**")
            for s in result["skipped_vectors"][:20]:
                st.write(f"- {s.get('chunk_id', s.get('row_id'))}: {s.get('reason')}")


def render(pipeline: Optional[Dict[str, Any]] = None) -> None:
    """Render the admin system status page."""
    if not require_role(["administrator"]):
        return

    inject_design_system()
    page_container()

    db_path = _get_db_path()
    faiss_path = _get_faiss_path()
    demo = is_demo_mode()

    # Page header
    st.markdown(
        "<div style='display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:1.5rem;'>"
        "<div>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>SYSTEM STATUS</div>"
        "<h1 style='font-weight:700;font-size:1.75rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;'>System Status</h1>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>Database, vector index, and platform configuration.</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if demo:
        notice(
            "Running in DEMO mode. Paths shown point to the isolated demo storage.",
            variant="info",
        )

    # Storage paths
    subheading("Storage Paths")
    db_info = _file_info(db_path)
    faiss_info = _file_info(faiss_path)

    c1, c2 = st.columns(2)
    with c1:
        with card():
            st.markdown(
                f"<div style='font-weight:600;color:var(--acp-text);'>Database</div>"
                f"<div style='font-size:0.8125rem;color:var(--acp-text-secondary);'>{db_path}</div>"
                f"<div style='font-size:0.8125rem;color:var(--acp-text-secondary);margin-top:0.25rem;'>"
                f"{'Exists' if db_info['exists'] else 'Not found'} "
                f"({db_info['size_bytes']:,} bytes)</div>",
                unsafe_allow_html=True,
            )
    with c2:
        with card():
            st.markdown(
                f"<div style='font-weight:600;color:var(--acp-text);'>FAISS Vector Index</div>"
                f"<div style='font-size:0.8125rem;color:var(--acp-text-secondary);'>{faiss_path}</div>"
                f"<div style='font-size:0.8125rem;color:var(--acp-text-secondary);margin-top:0.25rem;'>"
                f"{'Exists' if faiss_info['exists'] else 'Not found'} "
                f"({faiss_info['size_bytes']:,} bytes)</div>",
                unsafe_allow_html=True,
            )

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Index integrity diagnostic + recovery (administrator only)
    if pipeline:
        _render_index_integrity(pipeline)
        st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Mode status
    subheading("Operation Mode")
    mode_cols = st.columns(2)
    with mode_cols[0]:
        badge("Demo Mode" if demo else "Production Mode", variant="primary" if demo else "secondary")
        st.caption(
            "Demo mode uses isolated storage under data/demo/. "
            "Production data under data/ is never modified."
        )
    with mode_cols[1]:
        badge("Light Theme", variant="secondary")
        st.caption("Approved academic color palette active.")

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Demo controls (only visible in demo mode)
    if demo:
        subheading("Demo Controls")
        st.markdown(
            "<div style='font-size:0.875rem;color:var(--acp-text-secondary);margin-bottom:0.75rem;'>"
            "Reset all demo data to initial state. This cannot affect production data.</div>",
            unsafe_allow_html=True,
        )
        if st.button("Reset Demo Data", key="admin_reset_demo", type="secondary"):
            try:
                from demo_db_manager import reset_demo_data
                result = reset_demo_data()
                if result["status"] == "success":
                    st.success("Demo data reset successfully.")
                    st.rerun()
                else:
                    st.error(f"Reset failed: {result.get('errors', [])}")
            except Exception as e:
                st.error(f"Reset error: {e}")

    # Safety notice
    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)
    notice(
        "Production database and FAISS index are protected. "
        "Demo mode cannot access or modify production storage. "
        "Recovery actions require administrator authorization and operate on the "
        "currently active (demo or production) storage.",
        variant="info",
    )

    page_close()
