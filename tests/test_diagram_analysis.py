import json

from src.image_processing.diagram_analysis import (
    answer_image_follow_up,
    build_image_follow_up_prompt,
    build_vision_prompt,
    combine_image_analysis,
    format_academic_image_report,
    format_student_image_guide,
    parse_vision_response,
)


def _vision_json():
    return {
        "image_type": {
            "category": "flowchart_process_diagram",
            "description": "Three labeled boxes appear in a horizontal sequence.",
        },
        "general_description": "Three boxed stages with connecting arrows.",
        "visible_text": [
            {
                "text": "Extract",
                "status": "visually_readable",
                "ocr_word_ids": ["ocr-0001"],
                "evidence": "The label is visible above the left box.",
            },
            {
                "text": "Unreadable",
                "status": "uncertain",
                "ocr_word_ids": [],
                "evidence": "Small text cannot be resolved.",
            },
        ],
        "components": [
            {
                "id": "extract",
                "label": "Extract",
                "visual_features": "Outlined rectangle containing a table and cylinder.",
                "normalized_bbox": [0.2, 0.4, 0.2, 0.4],
                "ocr_word_ids": ["ocr-0001"],
                "group_id": "input-stage",
            },
            {
                "id": "transform",
                "label": "Transformation",
                "visual_features": "Outlined rectangle containing two gear shapes.",
                "normalized_bbox": [0.45, 0.4, 0.2, 0.4],
                "ocr_word_ids": ["ocr-0002"],
                "group_id": None,
            },
            {
                "id": "load",
                "label": None,
                "visual_features": "Outlined rectangle containing a cylinder.",
                "normalized_bbox": [0.7, 0.4, 0.2, 0.4],
                "ocr_word_ids": ["ocr-0003"],
                "group_id": None,
            },
        ],
        "connections": [
            {
                "source_id": "extract",
                "target_id": "transform",
                "connector": "arrow",
                "arrowhead_visible": True,
                "direction": "source_to_target",
                "evidence": "A right-facing arrowhead touches the next box.",
            },
            {
                "source_id": "transform",
                "target_id": "load",
                "connector": "arrow",
                "arrowhead_visible": False,
                "direction": "source_to_target",
                "evidence": "A line joins the two boxes.",
            },
            {
                "source_id": "load",
                "target_id": "missing",
                "connector": "arrow",
                "arrowhead_visible": True,
                "direction": "source_to_target",
                "evidence": "Not a valid endpoint.",
            },
        ],
        "groups": [
            {
                "id": "input-stage",
                "label": "Input group",
                "member_ids": ["extract", "unknown"],
                "evidence": "A visible surrounding outline.",
            }
        ],
        "diagram_interpretation": "The visible arrows connect the stages in order.",
        "uncertain_elements": ["The small label inside the right box."],
    }


def _ocr_data():
    return {
        "raw_text": "Extract Transform Toad",
        "text": "Extract Transform Toad",
        "words": [
            {
                "id": "ocr-0001",
                "text": "Extract",
                "confidence": 96.0,
                "x": 200,
                "y": 300,
                "width": 60,
                "height": 15,
                "normalized_bbox": [0.2, 0.4, 0.06, 0.02],
            },
            {
                "id": "ocr-0002",
                "text": "Toad",
                "confidence": 91.0,
                "x": 450,
                "y": 300,
                "width": 35,
                "height": 15,
                "normalized_bbox": [0.45, 0.4, 0.035, 0.02],
            },
            {
                "id": "ocr-0003",
                "text": "Load",
                "confidence": 42.0,
                "x": 700,
                "y": 300,
                "width": 30,
                "height": 15,
                "normalized_bbox": [0.7, 0.4, 0.03, 0.02],
            },
        ],
        "regions": [],
    }


def test_structured_vision_requires_supported_connections_and_direction():
    parsed = parse_vision_response(json.dumps(_vision_json()))

    assert parsed is not None
    assert parsed["image_type"]["category"] == "flowchart_process_diagram"
    assert len(parsed["connections"]) == 2
    assert parsed["connections"][0]["direction"] == "source_to_target"
    assert parsed["connections"][1]["direction"] == "unknown"
    assert parsed["groups"][0]["member_ids"] == ["extract"]


def test_ocr_vision_fusion_preserves_conflicts_and_uncertainty():
    raw_vision = json.dumps(_vision_json())
    layout = {
        "width": 1000,
        "height": 750,
        "aspect_ratio": 1.333,
        "resolution_status": "adequate",
    }
    heuristic = {
        "category": "educational_slide",
        "source": "image_layout_heuristic",
        "signals": ["landscape layout"],
    }
    result = combine_image_analysis(
        layout=layout,
        heuristic_category=heuristic,
        ocr=_ocr_data(),
        raw_vision=raw_vision,
        vision_model="moondream:latest",
        vision_model_digest="sha256:example",
        diagram_crop_used=True,
    )

    assert result["raw_vision_output"] == raw_vision
    assert result["raw_ocr_text"] == "Extract Transform Toad"
    assert result["image_type"]["category"] == "flowchart_process_diagram"
    assert result["components"][0]["label_reconciliation"] == "ocr_vision_agree"
    assert result["components"][1]["label_reconciliation"] == "ocr_vision_conflict"
    assert result["conflicts"][0]["resolution"] == "preserved_without_override"
    assert result["components"][2]["label_reconciliation"] == "ocr_candidate_unconfirmed"
    assert result["connections"][0]["direction"] == "source_to_target"
    assert result["connections"][1]["direction"] == "unknown"
    assert any(
        isinstance(item, dict) and item.get("text") == "Load"
        for item in result["uncertain_elements"]
    )
    assert list(result["sections"])[0].startswith("A.")
    assert list(result["sections"])[-1].startswith("I.")
    assert result["quality_assessment"]["vision_model_digest"] == "sha256:example"
    assert result["academic_explanation"]["text"]
    assert result["learning_points"]
    assert result["discussion_questions"]


def test_vision_prompt_matches_caption_model_capabilities():
    prompt = build_vision_prompt(
        "'Extract' (confidence 96%)",
        "educational_slide",
        {"aspect_ratio": 1.78},
    )

    assert "OCR candidates with word IDs" in prompt
    assert "educational_slide" in prompt
    assert "arrowhead is visible" in prompt
    assert "Return only one valid JSON object" in prompt


def test_invalid_or_non_json_vision_is_not_interpreted_as_graph():
    assert parse_vision_response("A process diagram with two arrows.") is None


def test_placeholder_vision_json_does_not_create_fake_components():
    raw = json.dumps({
        "image_type": {"category": "general_image"},
        "components": [
            {
                "id": "id",
                "label": "id",
                "visual_features": "id",
                "normalized_bbox": [0.2, 0.4, 0.2, 0.4],
            }
            for _ in range(8)
        ],
        "connections": [],
    })

    parsed = parse_vision_response(raw)

    assert parsed is not None
    assert parsed["components"] == []
    assert parsed["connections"] == []


def test_unverified_vision_caption_cannot_override_measured_structure():
    result = combine_image_analysis(
        layout={"width": 100, "height": 80},
        heuristic_category={
            "category": "technical_diagram",
            "source": "image_layout_heuristic",
            "signals": [],
        },
        ocr={"text": "Known label", "words": [], "regions": []},
        raw_vision=(
            "The background is brown and the chart contains a title. "
            + "Unverified model text. " * 25
        ),
        vision_model="moondream:latest",
        vision_model_digest="sha256:test",
        diagram_crop_used=False,
        visual_geometry={
            "components": [{
                "id": "panel-1",
                "label": "Known label",
                "visual_features": "outlined panel",
                "source": "image_geometry_and_ocr",
                "label_reconciliation": "ocr_verified",
            }],
            "connections": [],
            "groups": [],
        },
    )

    assert "Detected 1" in result["general_description"]
    assert "brown" not in result["academic_explanation"]["text"]
    assert any(
        item.get("type") == "vision_caption"
        and item.get("status") == "unverified_model_report"
        for item in result["uncertain_elements"]
    )
    assert result["quality_assessment"]["vision_caption_unverified"] is True


def test_academic_image_report_has_required_student_sections():
    result = combine_image_analysis(
        layout={"width": 1366, "height": 768},
        heuristic_category={
            "category": "flowchart_process_diagram",
            "source": "image_layout_heuristic",
            "signals": ["multiple OCR text lines"],
        },
        ocr={
            "raw_text": "Extract Transform Load",
            "text": "Extract Transform Load",
            "words": [],
            "regions": [],
        },
        raw_vision="",
        vision_model=None,
        vision_model_digest=None,
        diagram_crop_used=False,
        visual_geometry={
            "components": [
                {
                    "id": "stage-1",
                    "label": "Extract",
                    "visual_features": "outlined process panel",
                    "normalized_bbox": [0.1, 0.2, 0.2, 0.4],
                    "label_reconciliation": "ocr_verified",
                    "label_source": "ocr",
                },
                {
                    "id": "stage-2",
                    "label": "Transform",
                    "visual_features": "outlined process panel",
                    "normalized_bbox": [0.4, 0.2, 0.2, 0.4],
                    "label_reconciliation": "ocr_verified",
                    "label_source": "ocr",
                },
            ],
            "connections": [{
                "source_id": "stage-1",
                "target_id": "stage-2",
                "connector": "arrow",
                "arrowhead_visible": True,
                "direction": "source_to_target",
                "evidence": "A right-facing arrowhead is visible.",
                "source": "image_geometry",
            }],
            "groups": [],
        },
    )

    report = format_academic_image_report(result)

    assert "## 1. النص المستخرج من الصورة — Extracted Text" in report
    assert "## 2. تحليل عناصر المخطط — Diagram Analysis" in report
    assert "## 3. ماذا فهم النظام من الصورة؟ — Understanding and Interpretation" in report
    assert "## أسئلة للمناقشة" in report
    assert "مؤكد" in report
    assert "استنتاج" in report
    assert "Extract → Transform" in report


def test_student_interpretation_fuses_class_phase_ocr_and_arrows():
    phases = [
        ("phase-before", "1. BEFORE CLASS"),
        ("phase-during", "2. DURING CLASS"),
        ("phase-after", "3. AFTER CLASS"),
    ]
    result = combine_image_analysis(
        layout={"width": 975, "height": 404},
        heuristic_category={
            "category": "educational_slide",
            "source": "image_layout_heuristic",
            "signals": ["landscape layout"],
        },
        ocr={
            "raw_text": "",
            "text": (
                "1. BEFORE CLASS 2. DURING CLASS 3. AFTER CLASS "
                "Individual preparation Lecture and discussion "
                "Assessment and feedback Fragmented materials "
                "Uneven readiness Repeated explanations "
                "Limited learning visibility"
            ),
            "words": [],
            "regions": [],
        },
        raw_vision="",
        vision_model=None,
        vision_model_digest=None,
        diagram_crop_used=True,
        visual_geometry={
            "components": [
                {
                    "id": component_id,
                    "label": label,
                    "visual_features": "colored rectangular phase panel",
                    "source": "image_geometry_and_ocr",
                    "label_source": "contextual_ocr_inference",
                    "label_reconciliation": "contextual_ocr_inference",
                }
                for component_id, label in phases
            ],
            "connections": [
                {
                    "source_id": phases[index][0],
                    "target_id": phases[index + 1][0],
                    "connector": "arrow",
                    "arrowhead_visible": True,
                    "direction": "source_to_target",
                    "evidence": "A right-pointing arrowhead connects the panels.",
                    "source": "image_geometry",
                }
                for index in range(2)
            ],
            "groups": [],
        },
    )

    explanation = result["academic_explanation"]["text"]
    assert "Before Class, During Class, and After Class" in explanation
    assert "Measured right-pointing arrows" in explanation
    assert "fragmented materials, uneven readiness" in explanation
    assert result["discussion_questions"][0]["answer"].startswith(
        "It places individual preparation before class"
    )
    assert result["quality_assessment"]["vision_status"] == "unavailable"


def test_student_guide_contains_only_clean_learning_fields():
    analysis = {
        "general_description": "An ETL process diagram.",
        "image_type": {"category": "flowchart_process_diagram"},
        "ocr_text": "ETL is extraction, transformation, and loading.\nExtract\nTransform\nLoad",
        "components": [
            {
                "id": "stage-1",
                "label": "Extract",
                "visual_features": "Outlined process box",
                "normalized_bbox": [0.1, 0.2, 0.2, 0.3],
                "label_reconciliation": "ocr_verified",
            },
        ],
        "connections": [
            {
                "source_id": "stage-1",
                "target_id": "stage-2",
                "direction": "source_to_target",
                "arrowhead_visible": True,
                "evidence": "A visible right-facing arrowhead.",
            },
        ],
        "uncertain_elements": [
            {
                "type": "low_confidence_ocr_text",
                "text": "Tract",
                "confidence": 33.4,
            }
        ],
        "academic_explanation": {
            "text": "Extract starts the process.",
            "verified_observations": [],
            "interpretation": "Staged workflow",
        },
        "learning_points": [{
            "point": "ETL has three stages.",
            "evidence": "Visible prose.",
            "certainty": "text_observation",
        }],
        "discussion_questions": [{
            "type": "explanatory",
            "question": "What happens first?",
            "answer": "Extraction occurs first.",
            "evidence": "The first labeled stage.",
        }],
    }
    guide = format_student_image_guide(
        "ETL.png",
        {
            "image_analysis": analysis,
            "ocr_text": analysis["ocr_text"],
        },
    )

    assert guide["source_filename"] == "ETL.png"
    assert guide["overview"].startswith("This source explains ETL")
    assert guide["topic"] == "ETL and Data Warehouse Architecture"
    assert guide["extracted_paragraphs"] == [
        "ETL is extraction, transformation, and loading.\nExtract\nTransform\nLoad"
    ]
    assert guide["uncertain_text"][0]["text"] == "Tract"
    assert guide["components"][0]["status"] == "Verified by OCR"
    assert guide["relationships"][0]["relationship"] == "Extract → stage-2"
    assert guide["key_takeaways"][0]["point"] == "ETL has three stages."
    assert "bounding" not in json.dumps(guide).casefold()
    assert "confidence" not in json.dumps(guide).casefold()


def test_follow_up_uses_image_evidence_and_returns_local_answer():
    captured = {}

    class FakeLLM:
        def generate(self, **kwargs):
            captured.update(kwargs)
            return type("Response", (), {
                "success": True,
                "content": "The arrow connects Extract to Transform.",
                "model": "local-test",
            })()

    analysis = {
        "ocr_text": "Extract Transform",
        "components": [{"id": "a", "label": "Extract"}],
        "connections": [{"source_id": "a", "target_id": "b"}],
        "uncertain_elements": [],
    }
    prompt = build_image_follow_up_prompt(analysis, "What follows Extract?")
    result = answer_image_follow_up(analysis, "What follows Extract?", FakeLLM())

    assert "What follows Extract?" in prompt
    assert "Do not invent unreadable labels or relationships." in prompt
    assert result["answer"].startswith("The arrow")
    assert result["model"] == "local-test"
    assert captured["max_tokens"] == 512
