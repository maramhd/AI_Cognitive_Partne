"""UI state and demo data for the AI Cognitive Partner Platform.

This module holds prototype/demo data used by screens whose backend
integration is not yet connected. All data is clearly identified as demo
data and is never presented as a real backend result.
"""

from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Demo data markers
# ---------------------------------------------------------------------------

DEMO = "demo"  # sentinel used to tag demo-only data structures


def demo_data() -> Dict[str, Any]:
    """Return a bundle of prototype/demo data for disconnected screens.

    Each top-level key represents a screen/feature. Data is in-memory only
    and resets on every app run (Streamlit default). It is not persisted to
    any database and is not connected to the RAG pipeline.
    """
    return {
        "teacher": {
            "metrics": {
                "pending_submissions": 23,
                "pending_evaluations": 9,
                "active_courses": 4,
                "total_students": 116,
            },
            "needs_attention": [
                {
                    "student": "Marcus Sterling",
                    "id": "2024-9102",
                    "course": "Practical Entrepreneurship",
                    "assignment": "Business Model Canvas v2",
                    "section": "Section 03 \u2022 Milestone 2",
                    "submitted": "Oct 24, 2024",
                    "status": "Needs Review",
                    "status_variant": "critical",
                },
                {
                    "student": "Sofia Chen",
                    "id": "2024-8841",
                    "course": "Practical Entrepreneurship",
                    "assignment": "Customer Interview Synthesis",
                    "section": "12 Transcripts Cited",
                    "submitted": "Oct 24, 2024",
                    "status": "Pending Evaluation",
                    "status_variant": "info",
                },
                {
                    "student": "Anya Patel",
                    "id": "2024-4119",
                    "course": "Technology Commercialization",
                    "assignment": "Go-to-Market Strategy",
                    "section": "CAC / LTV Analysis",
                    "submitted": "Oct 23, 2024",
                    "status": "Needs Revision",
                    "status_variant": "warning",
                },
                {
                    "student": "David Kim",
                    "id": "2024-5220",
                    "course": "Design Thinking",
                    "assignment": "Final Venture Deck",
                    "section": "Pitch Deck Framework",
                    "submitted": "Oct 22, 2024",
                    "status": "In Review",
                    "status_variant": "outline",
                },
            ],
            "courses": [
                {
                    "code": "ENTR-301",
                    "name": "Practical Entrepreneurship",
                    "week": "Week 9 of 14",
                    "students": 48,
                    "pending": 8,
                    "velocity": "72%",
                },
                {
                    "code": "TECH-402",
                    "name": "Technology Commercialization",
                    "week": "Week 9 of 14",
                    "students": 36,
                    "pending": 9,
                    "velocity": "84%",
                },
                {
                    "code": "DES-210",
                    "name": "Design Thinking",
                    "week": "Week 7 of 14",
                    "students": 32,
                    "pending": 6,
                    "velocity": "61%",
                },
            ],
        },
        "courses": {
            "current": {
                "code": "ENTR-301",
                "name": "Practical Entrepreneurship",
                "instructor": "Dr. Elena Vance \u2022 Fall 2024 / Winter 2025 \u2022 Term Q3/Q4",
                "enrolled": 48,
                "approved_resources": 18,
                "active_tasks": 6,
            },
            "corpus": [
                {
                    "name": "Introduction to Entrepreneurship.pdf",
                    "type": "PDF (v2.1)",
                    "size": "4.2 MB",
                    "meta": "Primary Syllabus Reading",
                    "date": "Aug 28, 2024",
                    "approval": "Approved",
                    "publication": "Published",
                },
                {
                    "name": "Market Analysis Framework.pptx",
                    "type": "PPTX (v1.0)",
                    "size": "18.6 MB",
                    "meta": "Competitive Positioning Models",
                    "date": "Sep 12, 2024",
                    "approval": "Under Review",
                    "publication": "Staged",
                },
                {
                    "name": "Financial Planning Model.xlsx",
                    "type": "XLSX (v0.9)",
                    "size": "3.1 MB",
                    "meta": "Runway & Sensitivity Template",
                    "date": "Sep 22, 2024",
                    "approval": "Pending Review",
                    "publication": "Draft",
                },
                {
                    "name": "Customer Discovery Interview Guide.pdf",
                    "type": "PDF (v1.2)",
                    "size": "1.8 MB",
                    "meta": "Qualitative protocol",
                    "date": "Oct 01, 2024",
                    "approval": "Approved",
                    "publication": "Published",
                },
                {
                    "name": "Founder Interview Case Studies 2023.mp4",
                    "type": "MP4 (v1.0)",
                    "size": "182 MB",
                    "meta": "Historical Alumni Archives",
                    "date": "Oct 02, 2023",
                    "approval": "Superseded",
                    "publication": "Archived",
                },
            ],
        },
        "assignments": {
            "course": "ENT-402: Practical Entrepreneurship",
            "submissions": [
                {
                    "name": "Marcus Sterling",
                    "status": "Active",
                    "assignment": "BMC Assignment",
                    "date": "Oct 24",
                },
                {
                    "name": "Sofia Chen",
                    "status": "Pending",
                    "assignment": "Customer Interview",
                    "date": "Oct 24",
                },
                {
                    "name": "Anya Patel",
                    "status": "88%",
                    "assignment": "GTM Strategy",
                    "date": "Oct 23",
                },
                {
                    "name": "Liam O'Connor",
                    "status": "Revision",
                    "assignment": "Unit Economics",
                    "date": "Oct 22",
                },
            ],
            "evaluation": {
                "student": "Marcus Sterling",
                "file": "Marcus_Sterling_BMC_Assignment2.pdf",
                "final_grade": "92 / 100",
                "final_grade_letter": "A",
                "preliminary_ai_score": "92/100",
                "title": "Decentralized Clean Energy Micro-Grids: Scalable Business Model Canvas",
                "rubric": [
                    {"criterion": "1. Value Proposition Clarity", "score": 23, "max": 25, "qualitative": "Unclear focus"},
                    {"criterion": "2. Market Segmentation Evidence", "score": 24, "max": 25, "qualitative": "Anecdotal"},
                    {"criterion": "3. Financial & Channel Feasibility", "score": 22, "max": 25, "qualitative": "Speculative"},
                    {"criterion": "4. Academic Citations", "score": 23, "max": 25, "qualitative": "Non-peer"},
                ],
                "strengths": [
                    "Strong empirical customer discovery citations from Lecture 03.",
                    "The 14 person interviews substantiate willingness-to-pay elasticity.",
                ],
                "improvements": [
                    "Refine cost structure assumptions for year two scaling.",
                    "Integrate realistic battery degradation reserve provisions.",
                ],
            },
        },
        "students": {
            "course": "Practical Entrepreneurship (ENTR-301)",
            "cohort": "Cohort 2024 \u2022 32 Active Students",
            "directory": [
                {
                    "name": "Marcus Sterling",
                    "id": "#84920",
                    "level": "Senior Capstone",
                    "course": "ENTR-301",
                    "completion": "100% (6/6)",
                    "performance": "92.4%",
                    "status": "High Achievement",
                    "status_variant": "success",
                },
                {
                    "name": "Sofia Chen",
                    "id": "#84931",
                    "level": "Junior",
                    "course": "ENTR-301",
                    "completion": "100% (6/6)",
                    "performance": "88.0%",
                    "status": "On Track",
                    "status_variant": "info",
                },
                {
                    "name": "Liam O'Connor",
                    "id": "#84962",
                    "level": "Senior Capstone",
                    "course": "ENTR-301",
                    "completion": "100% (6/6)",
                    "performance": "95.2%",
                    "status": "Honors",
                    "status_variant": "success",
                },
                {
                    "name": "Anya Patel",
                    "id": "#84955",
                    "level": "Junior",
                    "course": "ENTR-301",
                    "completion": "83% (5/6)",
                    "performance": "79.1%",
                    "status": "Needs Attention",
                    "status_variant": "critical",
                },
                {
                    "name": "David Kim",
                    "id": "#84978",
                    "level": "Junior",
                    "course": "ENTR-301",
                    "completion": "83% (5/6)",
                    "performance": "82.4%",
                    "status": "On Track",
                    "status_variant": "info",
                },
            ],
            "selected": {
                "name": "Marcus Sterling",
                "id": "#84920",
                "level": "Senior Capstone",
                "course": "Practical Entrepreneurship (ENTR-301)",
                "cohort": "Cohort 2024",
                "milestones": "6/6 Completed",
                "avg": "92.4% (Top 5%)",
                "status": "High Achievement",
            },
        },
        "student": {
            "name": "Marcus Sterling",
            "id": "Candidate #84920",
            "gpa": "3.88 / 4.0",
            "week": "Fall 2024 \u2022 Academic Week 09",
            "days_to_milestone": "4 Days to Venture Milestone",
            "courses": [
                {
                    "code": "ENTR-301",
                    "name": "Practical Entrepreneurship",
                    "faculty": "Faculty Lead: Dr. Elena Vance",
                    "progress": 78,
                    "status": "Core Capstone",
                },
                {
                    "code": "TECH-402",
                    "name": "Technology Commercialization",
                    "faculty": "Prof. Arthur Pendleton \u2022 Lab 4B",
                    "progress": 65,
                    "status": "",
                },
                {
                    "code": "DES-210",
                    "name": "Design Thinking for Innovation",
                    "faculty": "Prof. Maya Lin \u2022 Studio 01",
                    "progress": 82,
                    "status": "",
                },
            ],
            "seminar": {
                "title": "Next Synchronous Seminar",
                "when": "Thursday 10:00 AM \u2022 Lecture Hall C (Cohort Beta)",
                "in": "In 2 days",
            },
            "assignments": [
                {
                    "title": "Business Model Canvas v2",
                    "subtitle": "Validated empirical iteration",
                    "course": "ENTR-301",
                    "due": "Oct 28",
                    "grade": "92 / 100",
                    "status": "",
                    "action": "View Feedback",
                },
                {
                    "title": "Financial Cashflow Model",
                    "subtitle": "Dynamic 3-statement pro forma",
                    "course": "ENTR-301",
                    "due": "Nov 04",
                    "grade": "",
                    "status": "In Progress",
                    "action": "Continue Work",
                },
                {
                    "title": "Customer Discovery Synthesis",
                    "subtitle": "20 qualitative founder interviews",
                    "course": "ENTR-301",
                    "due": "Nov 11",
                    "grade": "",
                    "status": "Not Started",
                    "action": "Start Module",
                },
            ],
            "feedback": {
                "by": "Dr. Elena Vance",
                "course": "Practical Entrepreneurship (ENTR-301)",
                "time": "Yesterday at 16:42",
                "quote": "Exceptional clarity in your empirical customer discovery citations. Please refine Year 2 cost structure before final submission.",
                "grade": "92/100",
            },
        },
        "my_learning": {
            "course": "Practical Entrepreneurship (ENTR-301)",
            "section": "Section 04 \u2022 Dr. Eleanor Vance",
            "progress": 78,
            "units": 4,
            "units_label": "Academic Credits (Core)",
            "syllabus": "Syllabus Synced",
            "ai_available": True,
            "ai_message": "Consult your cognitive assistant for synthesis critique and methodology checks on ENTR-301.",
            "assignments": [
                {
                    "title": "Milestone 02: Business Model Canvas v2",
                    "subtitle": "(Validated Empirical Iteration)",
                    "due": "Due Oct 28, 2024 \u2022 23:59 EST",
                    "weight": "Weight: 25% of Course Total",
                    "grade": "Evaluated (Grade: 92/100 A)",
                    "type": "Individual Deliverable",
                    "status": "Evaluation Complete",
                },
            ],
            "resources": [
                {
                    "name": "ENTR-301 Syllabus.pdf",
                    "kind": "Core Course Guide",
                    "size": "1.8 MB",
                },
                {
                    "name": "Business Model Canvas Guide.pdf",
                    "kind": "Analytical Framework",
                    "size": "3.4 MB",
                },
            ],
            "submission": {
                "file": "Marcus_Sterling_BMC_Assignment2.pdf",
                "meta": "Submitted Oct 24, 2:15 PM \u2022 4.2 MB \u2022 Evaluated PDF",
            },
            "faculty_commentary": {
                "by": "Dr. Eleanor Vance",
                "role": "Lead Evaluator",
                "evaluated": "Evaluated Oct 27, 2024 \u2022 10:45 AM EST",
                "quote": "Exceptional clarity in your customer interview synthesis. The linkage between the student segments and the value proposition was convincingly mapped. To achieve top marks on the final capstone, tighten the empirical cost assumptions in Section 4\u2014specifically customer acquisition costs (CAC) estimates.",
                "grade": "92 / 100",
                "grade_letter": "A",
            },
        },
        "workspace": {
            "course": "Practical Entrepreneurship (ENTR-301)",
            "session": "Syllabus Grounded",
            "sources": [
                {"name": "Introduction to Entrepreneurship.pdf", "pages": "pp. 1\u201345"},
                {"name": "Market Analysis Framework.pptx", "slides": "Slides 1\u201328 \u2022 Active Ref"},
                {"name": "Business Model Canvas Guide.pdf", "pages": "pp. 1\u201312"},
                {"name": "Financial Planning & Unit Economics.xlsx", "sheets": "Sheets 1\u20133"},
                {"name": "Entrepreneurship Lecture 03.mp4", "transcript": "Transcript (52m)"},
            ],
            "source_count": 5,
            "quick_actions": [
                {"label": "Explain market segmentation"},
                {"label": "Summarize the BMC"},
                {"label": "Help me understand Lecture 03"},
            ],
            "conversation": [
                {
                    "role": "assistant",
                    "content": "Welcome Marcus. I am your AI Cognitive Partner for Practical Entrepreneurship. Every response is strictly grounded in the 5 teacher-approved sources on the left. What would you like to explore?",
                },
                {
                    "role": "user",
                    "content": "Can you explain the difference between Total Addressable Market (TAM) and Serviceable Obtainable Market (SOM), and how it applies to our Assignment 2 Business Model Canvas?",
                },
                {
                    "role": "assistant",
                    "content": None,  # rendered by page
                },
            ],
            "synthesis": {
                "grounded": "100% Course Grounded",
                "sources_cited": [
                    {"label": "Market Analysis Framework.pptx", "loc": "Slide 14"},
                    {"label": "Lecture 03", "loc": "18:24"},
                ],
                "content": (
                    "**TAM (Total Addressable Market):** The aggregate global demand for a conceptual category or macro "
                    "solution without operational constraints. [Slide 14, p. 8]\n\n"
                    "**SOM (Serviceable Obtainable Market):** The realistic, defensible market portion your venture can "
                    "capture during Years 1\u20132, heavily throttled by operational capacity, distribution channels, and "
                    "sales cycles. [Slide 16, p. 11]\n\n"
                    "**Application to Assignment 2:** Size your Customer Segment based on verified bottom-up SOM customer "
                    "discovery interviews rather than top-down generic TAM figures."
                ),
            },
        },
    }
