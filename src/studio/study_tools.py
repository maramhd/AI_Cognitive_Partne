"""Prompt building and output parsing for the student Studio tools.

Design notes:

- Every tool reuses the existing ``RAGGenerator.generate_response`` for
  retrieval + grounded generation. This module only supplies the tool
  specific instruction and parses the returned text into structured data.
- Parsers are tolerant: a model that ignores the requested format falls
  back to a single raw item so the UI can still render something honest
  ("show the raw output") instead of failing.
- No tool ever fabricates content: if retrieval is empty the caller shows
  the model's "insufficient sources" answer as-is.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Shared instruction appended to every studio query
# ---------------------------------------------------------------------------
GROUNDING_RULES = (
    "Respond entirely in English. Use only the retrieved course sources and "
    "cite each factual claim with [1], [2], etc. If the sources are "
    "insufficient, say so clearly."
)

STUDIO_TOOL_PROMPTS: Dict[str, str] = {
    "Study Guide": (
        "Create a concise study guide from the course sources with these "
        "sections: Learning objectives; Main lecture takeaways; Important "
        "concepts; Key definitions; Relationships between concepts; Examples; "
        "Practical applications; Review questions; References to the source "
        "material (with citations)."
    ),
    "Key Concepts": (
        "Create a course glossary from the sources. For each concept give: "
        "Concept name; Clear definition; Short explanation; Practical example; "
        "Related concepts; Reference to the lecture or source it comes from. "
        "Use a numbered list, one block per concept."
    ),
    "Flashcards": (
        "Create 10 recall flashcards from the sources. Output EXACTLY this "
        "format, one card per two lines:\n"
        "Q: <question>\n"
        "A: <short answer grounded in the sources>\n"
        "Do not add facts that are not in the sources."
    ),
    "Practice Quiz": (
        "Create a 5-question practice quiz from the sources. Output EXACTLY "
        "this format, one question per block:\n"
        "Q<number> | <mcq|short> | concept: <course concept> | <question text>\n"
        "OPT: A) <option> B) <option> C) <option> D) <option>   (mcq only)\n"
        "ANSWER: <letter or short answer>\n"
        "WHY: <short explanation of the correct answer with a citation>\n"
        "Do not invent facts that are not in the sources."
    ),
    "Cohort FAQs": (
        "List common learner questions for this course with concise answers "
        "grounded in the sources. Format:\n"
        "Q: <question>\n"
        "A: <answer with citation>"
    ),
    "Learning Summary": (
        "Create an executive synthesis of the course materials: main themes, "
        "practical implications, and open questions."
    ),
}

# Tools whose output the UI parses into interactive components.
STRUCTURED_TOOLS = {"Flashcards", "Practice Quiz", "Cohort FAQs"}


def build_studio_query(tool: str, extra: str = "") -> str:
    """Return the full RAG query for a studio tool."""
    prompt = STUDIO_TOOL_PROMPTS.get(tool, tool)
    if extra:
        prompt = f"{prompt}\n\n{extra}"
    return f"{prompt} {GROUNDING_RULES}"


# ---------------------------------------------------------------------------
# Flashcards
# ---------------------------------------------------------------------------
_CARD_Q_RE = re.compile(r"^\s*Q\s*[:.\-]\s*(?P<q>.+)$", re.IGNORECASE)
_CARD_A_RE = re.compile(r"^\s*A\s*[:.\-]\s*(?P<a>.+)$", re.IGNORECASE)


def parse_flashcards(text: str) -> List[Dict[str, str]]:
    """Parse ``Q: ... / A: ...`` pairs. Falls back to one raw card."""
    cards: List[Dict[str, str]] = []
    current_q: Optional[str] = None
    current_a: Optional[str] = None
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        mq = _CARD_Q_RE.match(line)
        ma = _CARD_A_RE.match(line)
        if mq:
            if current_q and current_a:
                cards.append({"front": current_q, "back": current_a})
            current_q = mq.group("q").strip()
            current_a = None
        elif ma and current_q is not None:
            current_a = ma.group("a").strip()
        elif current_q is not None and current_a is None:
            current_q = f"{current_q} {line}".strip()
        elif current_q is not None and current_a is not None:
            current_a = f"{current_a} {line}".strip()
    if current_q and current_a:
        cards.append({"front": current_q, "back": current_a})
    if not cards and (text or "").strip():
        cards.append({"front": "Generated content", "back": text.strip()})
    return cards


# ---------------------------------------------------------------------------
# Practice quiz
# ---------------------------------------------------------------------------
_QUIZ_BLOCK_RE = re.compile(
    r"^\s*Q\s*(?P<num>\d+)\s*\|\s*(?P<kind>mcq|short)\s*\|"
    r"(?:\s*concept\s*:\s*(?P<concept>[^|]*))?\|?\s*(?P<question>.*)$",
    re.IGNORECASE,
)
_OPT_RE = re.compile(r"^\s*OPT\s*:\s*(?P<opts>.*)$", re.IGNORECASE)
_ANS_RE = re.compile(r"^\s*ANSWER\s*:\s*(?P<ans>.*)$", re.IGNORECASE)
_WHY_RE = re.compile(r"^\s*WHY\s*:\s*(?P<why>.*)$", re.IGNORECASE)
_OPTION_ITEM_RE = re.compile(r"\b([A-D])\)\s*([^A-D]+?)(?=\s+[A-D]\)|$)")


def parse_quiz(text: str) -> List[Dict[str, Any]]:
    """Parse the structured practice-quiz format into question dicts.

    Returns a list of::

        {"number", "kind" ("mcq"|"short"), "concept", "question",
         "options" (list, mcq only), "answer", "explanation"}

    Falls back to one raw short-answer question carrying the model output so
    the UI never silently drops content.
    """
    questions: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    def _close() -> None:
        nonlocal current
        if current and current.get("question"):
            if current["kind"] == "mcq" and not current["options"]:
                current["kind"] = "short"
            questions.append(current)
        current = None

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        mq = _QUIZ_BLOCK_RE.match(line)
        if mq:
            _close()
            question_text = (mq.group("question") or "").strip()
            current = {
                "number": int(mq.group("num")),
                "kind": (mq.group("kind") or "short").lower(),
                "concept": (mq.group("concept") or "").strip(),
                "question": question_text,
                "options": [],
                "answer": "",
                "explanation": "",
            }
            continue
        if current is None:
            continue
        mo = _OPT_RE.match(line)
        if mo:
            matches = _OPTION_ITEM_RE.findall(mo.group("opts"))
            current["options"] = [
                {"letter": letter.upper(), "text": option.strip()}
                for letter, option in matches
            ]
            continue
        ma = _ANS_RE.match(line)
        if ma:
            current["answer"] = ma.group("ans").strip()
            continue
        mw = _WHY_RE.match(line)
        if mw:
            current["explanation"] = mw.group("why").strip()
            continue
        if not current["question"]:
            current["question"] = line
        elif not current["answer"]:
            current["answer"] = line
        else:
            current["explanation"] = f"{current['explanation']} {line}".strip()
    _close()

    if not questions and (text or "").strip():
        questions.append({
            "number": 1,
            "kind": "short",
            "concept": "",
            "question": text.strip(),
            "options": [],
            "answer": "",
            "explanation": "",
        })
    for index, question in enumerate(questions, start=1):
        question.setdefault("number", index)
    return questions


def grade_mcq(question: Dict[str, Any], selected: str) -> bool:
    """True when the selected letter matches the stored answer letter."""
    expected = (question.get("answer") or "").strip().upper()[:1]
    return bool(expected) and selected.strip().upper()[:1] == expected


def grade_short(question: Dict[str, Any], given: str) -> Optional[bool]:
    """Best-effort keyword grading for short answers.

    Returns None when no answer key exists (the UI then treats the response
    as submitted-but-ungraded rather than guessing correctness).
    """
    expected = (question.get("answer") or "").strip().lower()
    given = (given or "").strip().lower()
    if not expected or not given:
        return None
    expected_tokens = set(re.findall(r"[a-zа-яё0-9]{3,}", expected))
    given_tokens = set(re.findall(r"[a-zа-яё0-9]{3,}", given))
    if not expected_tokens:
        return None
    overlap = len(expected_tokens & given_tokens)
    return overlap >= max(1, int(len(expected_tokens) * 0.5))


# ---------------------------------------------------------------------------
# Cohort FAQs (course-level aggregation, no per-student exposure)
# ---------------------------------------------------------------------------
_PII_PATTERNS = (
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[email]"),
    (re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[phone]"),
    (re.compile(r"\b(?:https?://|www\.)\S+\b"), "[link]"),
)


def anonymize_question(text: str) -> str:
    """Strip obvious personal identifiers from a student question."""
    cleaned = " ".join((text or "").split())
    for pattern, replacement in _PII_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def collect_cohort_questions(db_path: str, course_id: str,
                             limit: int = 20) -> List[Dict[str, Any]]:
    """Aggregate student questions for one course at cohort level.

    Returns ``[{"question", "asked_count"}]`` newest-aggregation first.
    Only the anonymized question text and a count are exposed - never the
    student id, conversation id, or full conversation.
    """
    import sqlite3

    if not db_path or not course_id:
        return []
    try:
        conn = sqlite3.connect(db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """SELECT m.content
                    FROM conversation_messages m
                    JOIN conversations c
                      ON c.conversation_id = m.conversation_id
                    WHERE c.course_id = ? AND m.role = 'user'
                    ORDER BY m.timestamp DESC
                    LIMIT 400""",
                (course_id,),
            ).fetchall()
        finally:
            conn.close()
    except Exception:
        return []

    buckets: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        anonymized = anonymize_question(row["content"] or "")
        if len(anonymized) < 8:
            continue
        key = anonymized.lower()
        entry = buckets.setdefault(
            key, {"question": anonymized, "asked_count": 0}
        )
        entry["asked_count"] += 1

    ordered = sorted(
        buckets.values(),
        key=lambda item: (-item["asked_count"], item["question"].lower()),
    )
    return ordered[:limit]
