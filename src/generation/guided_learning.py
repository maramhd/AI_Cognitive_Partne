"""Graduated-guidance (Socratic) interaction support for student chat.

This module supplies three things:

1. ``GUIDED_LEARNING_PROMPT`` - the pedagogical instruction block appended
   to the RAG system prompt when a student asks a question. It implements
   graduated guidance: understand -> identify concept -> retrieve -> ask
   what the student already knows -> encourage reasoning -> hint -> explain
   misconceptions -> example -> apply -> reflect. Direct answers remain
   allowed when the student explicitly asks, has already attempted the
   problem, the concept is too difficult to discover by questioning, an
   example is requested, or the teacher's guidance permits it.
2. ``identify_concept`` - lightweight keyword matching of a question against
   the teacher's concept map (no ML, deterministic, reviewable).
3. ``analyze_student_message`` - heuristic flags describing what a follow-up
   student message demonstrates (explanation, application, revision).

Everything here is *advisory interaction metadata*: it is recorded on the
conversation message for traceability and is never treated as mastery
evidence by the diagnostic system (chat remains participation evidence).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

GUIDED_LEARNING_PROMPT = """
--- GUIDED LEARNING (student mode) ---
You are a learning guide, not only an answer generator. Use graduated
guidance:
1. Understand the student's question and identify the relevant course
   concept from the retrieved sources.
2. When pedagogically appropriate, first ask what the student already
   understands about that concept before explaining.
3. Encourage the student to reason and explain their thinking.
4. Give a hint before a full explanation when the student is stuck.
5. If the student shows a misconception, address it directly and briefly.
6. Use a concrete example or practical application from the sources.
7. After explaining, ask the student to apply the concept on their own or
   to summarize what they learned.
Do NOT be rigidly Socratic. Give a direct, complete explanation when:
- the student explicitly asks for an explanation or the answer;
- the student has already attempted the problem;
- the concept is too difficult to reach by questioning alone;
- the student asks for an example;
- the teacher's TEACHER GUIDANCE section above permits direct answers.
Keep questions short (at most one per reply) so the student is never
frustrated by excessive questioning. Continue to cite sources with [1], [2].
If retrieval is insufficient, say so instead of guessing.
--- END GUIDED LEARNING ---
"""

# Heuristic markers (kept deliberately simple and deterministic).
_EXPLANATION_MARKERS = (
    "because", "in my own words", "i think", "i believe", "the reason",
    "it means that", "so that", "in other words", "as a result",
    "на самом деле", "потому что", "по-моему", "мне кажется",
)
_APPLICATION_MARKERS = (
    "for example", "for instance", "in my case", "if i apply", "applying this",
    "in practice", "real life", "example of", "i would use", "how to use",
    "пример", "на практике", "применить",
)
_REVISION_MARKERS = (
    "actually", "i meant", "i was wrong", "correction", "wait", "no,",
    "instead", "let me revise", "i changed my mind", "то есть нет",
)


def _tokenize(text: str) -> List[str]:
    return [
        token for token in re.split(r"[^0-9A-Za-zА-Яа-яЁё]+", (text or "").lower())
        if len(token) >= 3
    ]


def identify_concept(question: str, concepts: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the best-matching course concept for a question, or None.

    Deterministic keyword overlap between the question and each concept's
    name + keywords + lecture label (same tokenization rules as the
    diagnostic matcher). Never guesses: no match means None.
    """
    if not question or not concepts:
        return None
    question_tokens = set(_tokenize(question))
    if not question_tokens:
        return None
    best: Optional[Dict[str, Any]] = None
    best_score = 0
    for concept in concepts:
        concept_tokens = set(_tokenize(
            f"{concept.get('concept_name', '')} "
            f"{' '.join(concept.get('keywords') or [])} "
            f"{concept.get('lecture_label', '')}"
        ))
        score = len(question_tokens & concept_tokens)
        if score > best_score:
            best_score = score
            best = concept
    return best if best_score >= 2 else None


def analyze_student_message(text: str) -> Dict[str, bool]:
    """Heuristic interaction flags for one student message.

    These describe *interaction behaviour* only. They are stored in the
    message metadata for traceability and must never be counted as
    demonstrated mastery.
    """
    lowered = (text or "").lower()
    return {
        "provides_explanation": any(marker in lowered for marker in _EXPLANATION_MARKERS),
        "demonstrates_application": any(marker in lowered for marker in _APPLICATION_MARKERS),
        "revised_answer": any(marker in lowered for marker in _REVISION_MARKERS),
        "requests_direct_answer": bool(re.search(
            r"\b(just tell me|give me the (answer|solution)|explain (it|this) "
            r"(to me )?directly|what is the answer|покажи решение|объясни прямо)\b",
            lowered,
        )),
    }


def build_chat_metadata(
    query: str,
    response_text: str,
    concepts: List[Dict[str, Any]],
    sources: List[Dict[str, Any]],
    conversation_id: Optional[str] = None,
    student_message_flags: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """Assemble the interaction-evidence metadata stored with a chat turn.

    Records: student question length, matched concept, retrieved source
    references, whether the AI reply asks the student a follow-up question,
    and the student-message behaviour flags. Message length / question count
    are recorded as *activity*, explicitly marked non-mastery.
    """
    concept = identify_concept(query, concepts)
    source_refs = []
    for source in sources or []:
        entry = {
            "source_file": source.get("source_file"),
            "page_number": source.get("page_number"),
            "location": source.get("location"),
            "chunk_id": source.get("chunk_id"),
        }
        source_refs.append({k: v for k, v in entry.items() if v not in (None, "")})
    return {
        "guided_learning": True,
        "concept_id": (concept or {}).get("concept_id"),
        "concept_name": (concept or {}).get("concept_name"),
        "retrieved_sources": source_refs,
        "ai_asked_followup": _asks_followup_question(response_text),
        "student": student_message_flags or {},
        "activity_only": True,
    }


def _asks_followup_question(response_text: str) -> bool:
    """True when the AI reply ends with / contains a question to the student."""
    text = (response_text or "").strip()
    if not text:
        return False
    tail = text[-300:]
    return "?" in tail


def guidance_for_role(role: str) -> str:
    """Prompt block for the given role ('student' gets guided learning)."""
    return GUIDED_LEARNING_PROMPT if role == "student" else ""
