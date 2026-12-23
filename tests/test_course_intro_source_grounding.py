from ui.pages import ai_workspace


def test_new_conversation_welcome_shows_verbatim_source_not_ai_summary(monkeypatch):
    session = {
        "ws_active_conversation_id": "qa-conversation",
        "ws_course_intro_shown": set(),
    }
    monkeypatch.setattr(ai_workspace.st, "session_state", session)

    class CourseMaterials:
        def list_student_materials(self, student_id, course_id):
            assert student_id == "qa-student"
            assert course_id == "qa-course"
            return [
                {
                    "filename": "market-analysis.txt",
                    "metadata": {
                        "text_preview": (
                            "Market analysis evaluates customer segments and demand."
                        )
                    },
                }
            ]

    class MustNotGenerate:
        def generate(self, **_kwargs):
            raise AssertionError("Welcome content must not trigger LLM generation")

    result = ai_workspace._get_course_intro(
        "qa-student",
        "qa-course",
        "isolated-test.db",
        {
            "course_material_service": CourseMaterials(),
            "llm": MustNotGenerate(),
        },
    )

    assert "verbatim; not an AI-generated summary" in result
    assert "Source: market-analysis.txt" in result
    assert "Market analysis evaluates customer segments and demand." in result
    assert session["ws_course_intro_shown"] == {"qa-conversation"}
