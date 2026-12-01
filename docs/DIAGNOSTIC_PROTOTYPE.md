# Student Learning Diagnostic Prototype

A small, resource-efficient prototype that turns **existing** student evidence
into a preliminary, concept-level diagnostic report for teacher review.

> **Advisory only.** The report never grades a student, never invents
> evidence, and was not produced by training or fine-tuning any model.

## 1. Architecture (what exists vs what is new)

```
Existing                                  New (prototype)
------                                    ---------------
conversation_messages ─┐
student_learning_activity ─┤
student_submissions +      ├─▶ evidence_collector ─▶ EV-1..EV-n
instructor_final_grades ─┤                      │
ai_preliminary_assessments ─┤                   ▼
student_assessment_scores ─┘        rule baseline (concept map + score bands)
                                                 │
course_ai_prompts (Teacher Guidance) ────────────┤
                                                 ▼
                                    optional local LLM (qwen3:1.7b)
                                    narrative + concept refinement
                                                 │
                                    validation guardrails
                                                 │
                                    student_diagnostic_reports (SQLite)
                                                 │
                                    ui/pages/student_diagnostic_report.py
```

New modules:

| File | Responsibility |
|---|---|
| `src/assessment/concept_map_service.py` | teacher-defined `course_concepts` table (CRUD) |
| `src/assessment/evidence_collector.py` | read-only collection of existing evidence → `EV-n` ids |
| `src/assessment/diagnostic_service.py` | rule baseline, optional LLM refinement, validation, EN/RU templates, report storage |
| `ui/concept_map_panel.py` | shared concept-map editor (Course Management tab + report page) |
| `ui/pages/student_diagnostic_report.py` | teacher page: course → student → language → report → review |

Modified: `app.py` (table ensure + page registry), `ui/navigation.py`
(teacher menu entry), `ui/pages/__init__.py`, `ui/pages/course_management.py`
(4th "Concept Map" tab + guidance help text).

## 2. Database changes

Two new tables, created lazily with `CREATE TABLE IF NOT EXISTS`
(no existing table or row is modified):

- `course_concepts(concept_id, course_id, lecture_label, concept_name, keywords, sort_order, created_by, created_at)`
- `student_diagnostic_reports(report_id, course_id, student_id, report_language, method, report_json, generated_at, teacher_review_status, teacher_notes, reviewed_by, reviewed_at)`

## 3. Methodology (hybrid, explainable)

1. **Concept map** – the teacher lists the course concepts by lecture with
   keywords. Manual, because it is free, reviewable and deterministic.
2. **Evidence collection** – read-only queries over tables the app already
   writes. Every item gets an id (`EV-1`, …) so any conclusion can be traced.
3. **Rule baseline** – keyword match evidence → concept; score bands on
   *correctness-bearing* evidence only:
   `mastered ≥ 80`, `developing 60–79`, `needs_support < 60`,
   otherwise `insufficient_evidence`. Questions and activity show
   participation, never mastery.
4. **Optional LLM refinement** – one `qwen3:1.7b` call with teacher guidance,
   the evidence list and the baseline. Output uses English section labels
   (stable parsing) with the body written in the requested language.
5. **Validation guardrails** – unknown evidence ids are dropped, a concept
   line with no surviving citation falls back to the rule baseline, and
   `mastered` is only accepted when a cited graded item is at or above the
   mastery band.
6. **Offline fallback** – if the model is unavailable or errors, the
   deterministic report is produced unchanged (`method = rules_only`).

### Indicators implemented

| Indicator | Source | Notes |
|---|---|---|
| Evidence Sufficiency | count/diversity of evidence per concept | High / Medium / Low / – |
| Knowledge Accuracy | instructor grades | the only correctness signal available |
| Conceptual vs Application | LLM observation, evidence-cited | advisory prose only |
| Consistency | multiple graded items | reflected in confidence |
| Participation | chat questions, submissions, activity events | counts only |

### Indicators deliberately excluded (no data yet)

Independence / hint reliance, Feedback Response, time-on-task, quiz
correctness, per-attempt history. The report states this explicitly instead
of guessing. **No numeric mastery scores** are produced — four categorical
statuses plus evidence counts, to avoid false precision.

## 4. Teacher Guidance changes

Teacher guidance (`course_ai_prompts`) was already injected into every
student-chat RAG call. It is now **also** injected into the diagnostic LLM
prompt as binding educational rules (`TEACHER GUIDANCE:` section), and the
Course Management → AI Guidance help text documents both uses. Guidance stays
configurable stored text — it is *not* model training.

## 5. Languages (English / Russian)

- Deterministic sections (labels, statuses, difficulties, recommendations,
  behavior, disclaimer) come from a template dictionary in both languages.
- The optional LLM narrative receives an explicit language instruction; the
  parsing labels stay English, so parsing is language-independent.
- Retrieval already supports Russian sources (multilingual-e5-small +
  Cyrillic-aware grounding), so no new model or hardware is required.

## 6. Testing

`tests/test_diagnostic_prototype.py` (19 tests, offline, fake LLM):

- Concept-map CRUD.
- Evidence collection ids/counts and tolerance of missing tables.
- Four simulated profiles: **A** strong/independent → mastered;
  **B** definitions but weak application → no mastery from chat alone;
  **C** repeated errors → needs support; **D** one message → insufficient
  evidence everywhere.
- Every cited evidence id must exist; `mastered` requires a graded citation.
- The four profiles must produce four different status patterns.
- EN and RU report labels/prompts.
- LLM guardrails (invented `EV-99` dropped, band enforcement), guidance
  injection, offline fallback.
- Report persistence and teacher review round-trip.

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_diagnostic_prototype.py -q`

## 7. Limitations

- Concept coverage depends on the teacher's keyword map (retrieval-based
  auto-tagging is future work).
- No quiz/hint/attempt data exists in the app, so independence and hint
  reliance cannot be measured yet.
- The LLM narrative is advisory prose; only the validated status/evidence
  pairs are structured facts.
- Pre/post scores are course-level and are therefore never attributed to a
  single concept.
- One grade per concept is common, so confidence rarely reaches "High".

## 8. Recommendations for future work / scientific validation

1. Record quiz items with correctness and hint requests (small event schema)
   to unlock Independence and Feedback-Response indicators.
2. Attach concept tags to chunks (or embed-based auto-tagging with teacher
   confirmation) instead of keyword matching only.
3. Longitudinal snapshots: store reports per date and measure status
   transitions over time.
4. Validation study: compare AI statuses with instructor judgments on a
   labelled cohort; report precision/recall per status and calibration of
   the confidence bands.
5. Keep the model fixed (no fine-tuning) and evaluate prompt variants
   offline against a golden evidence set.
