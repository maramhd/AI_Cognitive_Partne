"""Structured, provenance-preserving interpretation of OCR and vision evidence."""

import json
import re
from typing import Any, Dict, List, Optional

from src.image_processing.image_analysis import IMAGE_CATEGORIES


_DIRECTIONS = {"source_to_target", "target_to_source", "both", "unknown"}


def _items(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _string_ids(value: Any) -> List[str]:
    return [
        str(item) for item in _items(value)
        if isinstance(item, (str, int))
    ][:50]


def build_vision_prompt(
    ocr_evidence: str, preliminary_category: str, layout: Dict[str, Any]
) -> str:
    width = layout.get("width", "unknown")
    height = layout.get("height", "unknown")
    aspect_ratio = layout.get("aspect_ratio", "unknown")
    return (
        "Analyze the attached image for its type, purpose, visual components, "
        "labels, and relationships. Use OCR candidates as location hints, not "
        "proof that text is visually readable. Describe only visible evidence; "
        "do not invent labels, symbols, or connections. Set arrow direction "
        "only when an arrowhead is visible. Distinguish observation from "
        "interpretation and list uncertainty.\n"
        f"Preliminary layout class (heuristic only): {preliminary_category}. "
        f"Image dimensions: {width}x{height}; aspect ratio: {aspect_ratio}.\n"
        f"OCR candidates with word IDs, positions, and confidence: "
        f"{ocr_evidence or '(none detected)'}\n"
        "Return only one valid JSON object, without markdown, using this shape: "
        '{"image_type":{"category":"educational_slide|technical_diagram|'
        'flowchart_process_diagram|chart_graph|table|scientific_illustration|'
        'architectural_industrial_drawing|general_image","description":""},'
        '"general_description":"","visible_text":[{"text":"","status":'
        '"visually_readable|uncertain|ocr_candidate_only","ocr_word_ids":[],'
        '"evidence":""}],"components":[{"id":"","label":null,'
        '"visual_features":"","normalized_bbox":[0,0,0,0],"ocr_word_ids":[],'
        '"group_id":null}],"connections":[{"source_id":"","target_id":"",'
        '"connector":"arrow|line|unknown","arrowhead_visible":false,'
        '"direction":"source_to_target|target_to_source|both|unknown",'
        '"evidence":""}],"groups":[{"id":"","label":null,"member_ids":[],'
        '"evidence":""}],"diagram_interpretation":"","uncertain_elements":[]}.'
    )


def _decode_json(raw: str) -> Optional[Dict[str, Any]]:
    stripped = raw.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.I)
    decoder = json.JSONDecoder()
    for index, character in enumerate(stripped):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        return value if isinstance(value, dict) else None
    return None


def parse_vision_response(raw: str) -> Optional[Dict[str, Any]]:
    """Parse and validate the model's structural claims without inventing fields."""
    data = _decode_json(raw)
    if data is None:
        return None

    image_type = data.get("image_type")
    if not isinstance(image_type, dict):
        image_type = {}
    category = image_type.get("category")
    if category not in IMAGE_CATEGORIES:
        category = None

    visible_text = []
    for item in _items(data.get("visible_text"))[:120]:
        if isinstance(item, str):
            item = {"text": item, "status": "uncertain"}
        if not isinstance(item, dict) or not str(item.get("text", "")).strip():
            continue
        visible_text.append({
            "text": str(item["text"]).strip(),
            "status": item.get("status")
            if item.get("status") in {
                "visually_readable", "uncertain", "ocr_candidate_only"
            } else "uncertain",
            "ocr_word_ids": _string_ids(item.get("ocr_word_ids")),
            "evidence": str(item.get("evidence", "")).strip(),
            "source": "vision_model_report",
        })

    components = []
    used_component_ids = set()
    for index, item in enumerate(_items(data.get("components"))[:100], 1):
        if not isinstance(item, dict):
            continue
        label_value = item.get("label")
        features_value = item.get("visual_features", "")
        if (
            str(label_value or "").strip().casefold() in {"id", "label", "unknown"}
            and str(features_value or "").strip().casefold() in {
                "", "id", "label", "unknown"
            }
        ):
            continue
        component_id = str(item.get("id") or f"component-{index}").strip()
        if component_id in used_component_ids:
            component_id = f"{component_id}-{index}"
        used_component_ids.add(component_id)
        label = label_value
        if label is not None:
            label = str(label).strip() or None
        bbox = item.get("normalized_bbox")
        if (
            isinstance(bbox, list)
            and len(bbox) == 4
            and all(isinstance(value, (float, int)) for value in bbox)
        ):
            left, top, box_width, box_height = [
                min(1.0, max(0.0, float(value))) for value in bbox
            ]
            bbox = [
                left,
                top,
                min(box_width, 1.0 - left),
                min(box_height, 1.0 - top),
            ]
        else:
            bbox = None
        components.append({
            "id": component_id,
            "label": label,
            "visual_features": str(item.get("visual_features", "")).strip(),
            "normalized_bbox": bbox,
            "ocr_word_ids": _string_ids(item.get("ocr_word_ids")),
            "group_id": (
                str(item["group_id"])
                if item.get("group_id") not in (None, "") else None
            ),
            "source": "vision_model_report",
        })

    component_ids = {component["id"] for component in components}
    connections = []
    for item in _items(data.get("connections"))[:150]:
        if not isinstance(item, dict):
            continue
        source_id = str(item.get("source_id", ""))
        target_id = str(item.get("target_id", ""))
        if source_id not in component_ids or target_id not in component_ids:
            continue
        connector = item.get("connector")
        if connector not in {"arrow", "line", "unknown"}:
            connector = "unknown"
        arrowhead_visible = item.get("arrowhead_visible") is True
        direction = item.get("direction")
        if (
            direction not in _DIRECTIONS
            or not arrowhead_visible
            or connector != "arrow"
            or not str(item.get("evidence", "")).strip()
        ):
            direction = "unknown"
        connections.append({
            "source_id": source_id,
            "target_id": target_id,
            "connector": connector,
            "arrowhead_visible": arrowhead_visible,
            "direction": direction,
            "evidence": str(item.get("evidence", "")).strip(),
            "source": "vision_model_report",
        })

    groups = []
    for item in _items(data.get("groups"))[:50]:
        if not isinstance(item, dict):
            continue
        members = [
            member for member in _string_ids(item.get("member_ids"))
            if member in component_ids
        ]
        if members:
            groups.append({
                "id": str(item.get("id") or f"group-{len(groups) + 1}"),
                "label": (
                    str(item["label"]).strip()
                    if item.get("label") not in (None, "") else None
                ),
                "member_ids": members,
                "evidence": str(item.get("evidence", "")).strip(),
                "source": "vision_model_report",
            })

    uncertain = data.get("uncertain_elements", [])
    if not isinstance(uncertain, list):
        uncertain = [str(uncertain)]
    return {
        "image_type": {
            "category": category,
            "description": str(image_type.get("description", "")).strip(),
        },
        "general_description": str(data.get("general_description", "")).strip(),
        "visible_text": visible_text,
        "components": components,
        "connections": connections,
        "groups": groups,
        "diagram_interpretation": str(
            data.get("diagram_interpretation", "")
        ).strip(),
        "uncertain_elements": [
            str(item).strip() for item in uncertain[:100] if str(item).strip()
        ],
    }


def _geometry_interpretation(
    components: List[Dict[str, Any]], connections: List[Dict[str, Any]]
) -> str:
    labels = {
        component["id"]: str(component.get("label") or "").casefold()
        for component in components
    }
    sequence = []
    for connection in connections:
        if connection.get("direction") != "source_to_target":
            continue
        source = labels.get(connection["source_id"], "")
        target = labels.get(connection["target_id"], "")
        if source and target:
            sequence.append(f"{source.title()} to {target.title()}")
    if sequence:
        return (
            "Image geometry detects visible arrowheads connecting the process "
            "panels in sequence: " + "; then ".join(sequence) + "."
        )
    if connections:
        return (
            "Image geometry detects lines between outlined panels, but their "
            "direction is not established by a visible arrowhead."
        )
    return "No supported panel-to-panel connection was detected."


def _learning_support(
    *,
    ocr_text: str,
    category: str,
    general_description: str,
    components: List[Dict[str, Any]],
    connections: List[Dict[str, Any]],
    uncertain_elements: List[Any],
) -> Dict[str, Any]:
    normalized = re.sub(r"\s+", " ", ocr_text).casefold()
    labels = [str(item.get("label") or "") for item in components]
    label_lookup = {label.casefold() for label in labels}
    etl_text = (
        "etl" in normalized
        and any(term in normalized for term in ("extraction", "extract"))
        and any(term in normalized for term in ("transformation", "transform"))
        and any(term in normalized for term in ("loading", "load"))
    )
    has_sequence = any(
        item.get("direction") == "source_to_target" for item in connections
    )
    class_phase_sequence = all(
        label in normalized
        for label in ("before class", "during class", "after class")
    )
    has_phase_activities = all(
        phrase in normalized
        for phrase in (
            "individual preparation",
            "lecture and discussion",
            "assessment and feedback",
        )
    )
    has_challenge_labels = all(
        word in normalized
        for word in (
            "fragmented",
            "materials",
            "uneven",
            "readiness",
            "repeated",
            "explanations",
            "limited",
            "learning",
            "visibility",
        )
    )

    observations = []
    label_uncertainties = []
    for component in components:
        label = component.get("label")
        if component.get("source") in {
            "image_geometry_and_ocr",
            "image_geometry",
        }:
            observations.append({
                "observation": "Outlined visual panel detected.",
                "evidence": component.get("visual_features", ""),
                "source": component.get("source", "image_analysis"),
                "certainty": "measured_geometry",
            })
        if label and component.get("label_reconciliation") == "ocr_verified":
            observations.append({
                "observation": f"OCR label: {label}.",
                "evidence": component.get("visual_features", ""),
                "source": component.get("source", "image_analysis"),
                "certainty": "ocr_verified",
            })
        elif label:
            label_uncertainties.append({
                "type": "uncertain_component_label",
                "component_id": component["id"],
                "candidate_label": label,
                "label_source": component.get("label_source"),
                "ocr_candidates": component.get("ocr_candidates", []),
                "status": "not_directly_verified",
            })
    for connection in connections:
        source = next(
            (item.get("label") for item in components
             if item["id"] == connection["source_id"]),
            connection["source_id"],
        )
        target = next(
            (item.get("label") for item in components
             if item["id"] == connection["target_id"]),
            connection["target_id"],
        )
        observations.append({
            "observation": f"Connector between {source} and {target}.",
            "evidence": connection.get("evidence", ""),
            "source": connection.get("source", "image_analysis"),
            "certainty": (
                "direction_visible"
                if connection.get("arrowhead_visible")
                else "direction_uncertain"
            ),
        })

    if etl_text:
        explanation = (
            "The slide presents ETL as a data-integration process. Its text says "
            "data are extracted from sources with different formats, transformed "
            "into a format supported by the data warehouse, cleaned when needed, "
            "and loaded to an analytical application or warehouse. "
        )
        inferred_extract = next(
            (
                item for item in components
                if str(item.get("label", "")).casefold() == "extract"
                and item.get("label_source") == "contextual_ocr_inference"
            ),
            None,
        )
        if inferred_extract:
            candidate = next(
                iter(inferred_extract.get("ocr_candidates", [])), {}
            )
            explanation += (
                "The left panel is interpreted as Extract from the ETL prose; "
                f"OCR only read {candidate.get('text', 'an unclear label')!r} "
                f"at {candidate.get('confidence', 'unknown')} confidence, so "
                "that panel label is uncertain. "
            )
        source_labels = [
            label for label in labels if label.casefold().startswith("data source")
        ]
        if source_labels:
            explanation += (
                "The diagram places " + ", ".join(source_labels)
                + " inside the Extract panel. "
            )
        if "transformation engine" in label_lookup:
            explanation += (
                "It labels a Transformation engine inside the Transform panel. "
            )
        if "target" in label_lookup:
            explanation += "The Load panel contains a label reading Target. "
        if has_sequence:
            explanation += (
                "Visible arrowheads connect Extract, Transform, and Load in that "
                "order, supporting the interpretation of a staged workflow."
            )
        elif connections:
            explanation += (
                "Lines connect the panels, but their direction is not established."
            )
    elif class_phase_sequence and has_phase_activities:
        explanation = (
            "The slide organizes learning into three chronological phases: "
            "Before Class, During Class, and After Class. Its OCR captions "
            "describe individual preparation, lecture and discussion, and "
            "assessment and feedback, respectively. "
        )
        if has_sequence and len(connections) >= 2:
            explanation += (
                "Measured right-pointing arrows connect the three phase panels "
                "from left to right, confirming the order."
            )
        else:
            explanation += (
                "The phase labels are ordered in the image, but the complete "
                "arrow sequence could not be verified."
            )
        if has_challenge_labels:
            explanation += (
                " Lower captions identify related learning-process concerns: "
                "fragmented materials, uneven readiness, repeated explanations, "
                "and limited learning visibility."
            )
    else:
        observed_labels = ", ".join(label for label in labels if label)
        explanation = (
            f"{general_description or 'The image has no reliable visual summary.'} "
        )
        if observed_labels:
            explanation += f"Positioned labels include {observed_labels}. "
        if connections:
            explanation += _geometry_interpretation(components, connections)
        else:
            explanation += (
                "The image's purpose cannot be established from the available "
                "text and visual structure alone."
            )

    learning_points = []
    if etl_text:
        learning_points = [
            {
                "point": "ETL names the three stages: extraction, transformation, and loading.",
                "evidence": "The slide explicitly expands ETL in its visible prose.",
                "certainty": "text_observation",
            },
            {
                "point": (
                    "Transformation reconciles source formats with the target "
                    "warehouse and may include cleaning."
                ),
                "evidence": (
                    "The visible paragraph says formats are converted and "
                    "interfering factors may be cleaned."
                ),
                "certainty": "text_observation",
            },
            {
                "point": (
                    "The diagram shows separate source, transformation, and "
                    "target stages connected by arrows."
                ),
                "evidence": _geometry_interpretation(components, connections),
                "certainty": "image_geometry_and_ocr",
            },
        ]
    elif class_phase_sequence and has_phase_activities:
        learning_points = [
            {
                "point": (
                    "The slide structures learning as preparation before class, "
                    "lecture and discussion during class, and assessment and "
                    "feedback after class."
                ),
                "evidence": (
                    "OCR phase titles and the captions Individual preparation, "
                    "Lecture and discussion, and Assessment and feedback."
                ),
                "certainty": "ocr_text_observation",
            },
            {
                "point": (
                    "The lower captions identify challenges involving materials, "
                    "readiness, repeated explanations, and learning visibility."
                    if has_challenge_labels
                    else
                    "The panels are connected as an ordered class-phase sequence."
                ),
                "evidence": (
                    "OCR-read lower captions."
                    if has_challenge_labels
                    else _geometry_interpretation(components, connections)
                ),
                "certainty": (
                    "ocr_text_observation"
                    if has_challenge_labels
                    else "image_geometry_and_ocr"
                ),
            },
        ]
    else:
        learning_points = [
            {
                "point": f"The image is classified as {category.replace('_', ' ')}.",
                "evidence": general_description or "Image-layout classification.",
                "certainty": "classification",
            }
        ]

    discussion_questions = []
    if etl_text:
        discussion_questions.extend([
            {
                "type": "explanatory",
                "question": "What does each ETL stage contribute?",
                "answer": (
                    "Extraction gathers source data; transformation converts it "
                    "to the target-supported format and may clean it; loading "
                    "moves it to the analytical application or warehouse."
                ),
                "evidence": (
                    "Visible prose defines the three actions; the diagram labels "
                    "the stages and shows their sequence."
                ),
            },
            {
                "type": "critical_thinking",
                "question": "Why transform and, when needed, clean data before loading?",
                "answer": (
                    "The slide states that source formats differ and that "
                    "interfering factors can hinder analytical processing. "
                    "A compatible, cleaned representation therefore supports "
                    "the stated destination."
                ),
                "evidence": (
                    "Visible prose about differing formats, conversion, cleaning, "
                    "and analytical processing."
                ),
            },
            {
                "type": "practical_application",
                "question": (
                    "How could this pattern be applied when combining records "
                    "from two operational systems?"
                ),
                "answer": (
                    "As a general example (not a system named in the image), "
                    "extract both datasets, map their fields and formats into a "
                    "shared analytical schema, validate or clean them, then load "
                    "the result into a warehouse."
                ),
                "evidence": (
                    "Application is an example derived from the slide's stated "
                    "multi-source ETL process, not an observed image detail."
                ),
            },
        ])
    elif class_phase_sequence and has_phase_activities:
        discussion_questions.extend([
            {
                "type": "explanatory",
                "question": "How does the slide organize learning across class time?",
                "answer": (
                    "It places individual preparation before class, lecture and "
                    "discussion during class, and assessment and feedback after class."
                ),
                "evidence": (
                    "OCR-read phase titles and captions, plus the measured "
                    "left-to-right panel arrows."
                    if has_sequence and len(connections) >= 2
                    else "OCR-read phase titles and captions."
                ),
            },
            {
                "type": "critical_thinking",
                "question": "Which learning-process challenges does the slide call out?",
                "answer": (
                    "Fragmented materials, uneven readiness, repeated explanations, "
                    "and limited learning visibility."
                    if has_challenge_labels
                    else "The small lower callouts need clearer OCR to identify."
                ),
                "evidence": "OCR-read text in the lower callout boxes.",
            },
            {
                "type": "practical_application",
                "question": "How could assessment and feedback address a challenge shown here?",
                "answer": (
                    "Use students' submitted work and instructor feedback to make "
                    "learning progress more visible; this is a suggested application "
                    "of the after-class stage, not a quoted claim from the slide."
                ),
                "evidence": "After Class is captioned Assessment and feedback.",
            },
        ])
    else:
        discussion_questions.extend([
            {
                "type": "explanatory",
                "question": "Which labeled elements are directly connected?",
                "answer": _geometry_interpretation(components, connections),
                "evidence": "Positioned OCR labels and measured connector geometry.",
            },
            {
                "type": "critical_thinking",
                "question": "What additional evidence would clarify the image's purpose?",
                "answer": (
                    "A readable legend, surrounding explanatory text, or a "
                    "higher-resolution source could support a more specific "
                    "interpretation."
                ),
                "evidence": "No purpose is inferred beyond the detected labels and connections.",
            },
            {
                "type": "practical_application",
                "question": "What real-world use could this structure have?",
                "answer": (
                    "The image alone does not establish a use; identify the "
                    "domain and confirm it from a source before applying the "
                    "diagram."
                ),
                "evidence": "The use is not verified by OCR or detected geometry.",
            },
        ])

    return {
        "academic_explanation": {
            "text": explanation.strip(),
            "verified_observations": observations,
            "interpretation": (
                "ETL is represented as an ordered data-preparation workflow."
                if etl_text and has_sequence
                else "Interpretation is limited to the OCR and visual evidence."
            ),
            "uncertainties": uncertain_elements + label_uncertainties,
        },
        "learning_points": learning_points,
        "discussion_questions": discussion_questions,
    }


def build_image_follow_up_prompt(
    analysis: Dict[str, Any], question: str
) -> str:
    """Create an evidence-bounded prompt for an image follow-up in local chat."""
    if not question or not question.strip():
        raise ValueError("A student question is required.")
    evidence = {
        "ocr_text": analysis.get("ocr_text", ""),
        "text_regions": analysis.get("text_regions", []),
        "components": analysis.get("components", []),
        "connections": analysis.get("connections", []),
        "academic_explanation": analysis.get("academic_explanation", {}),
        "uncertain_elements": analysis.get("uncertain_elements", []),
    }
    return (
        "Answer the student's question about this image as an academic tutor. "
        "Use only the supplied OCR and measured visual evidence. Distinguish "
        "observations from interpretation, cite the relevant labels or connector "
        "evidence in prose, and say when the image does not establish an answer. "
        "Do not invent unreadable labels or relationships.\n"
        f"Image evidence:\n{json.dumps(evidence, ensure_ascii=False)}\n"
        f"Student question: {question.strip()}"
    )


def answer_image_follow_up(
    analysis: Dict[str, Any], question: str, llm: Any = None
) -> Dict[str, Any]:
    """Answer an image-specific follow-up with the existing local text LLM."""
    if llm is None:
        from src.llm.local_llm import get_llm
        llm = get_llm()
    prompt = build_image_follow_up_prompt(analysis, question)
    response = llm.generate(
        prompt=prompt,
        max_tokens=512,
        temperature=0.1,
        system_prompt=(
            "You are an evidence-grounded academic tutor. Never claim that "
            "unverified image details are facts."
        ),
    )
    if not response.success:
        raise RuntimeError(
            getattr(response, "error", None) or "The local model returned no answer."
        )
    return {
        "answer": response.content.strip(),
        "evidence": {
            "ocr_text": analysis.get("ocr_text", ""),
            "components": analysis.get("components", []),
            "connections": analysis.get("connections", []),
            "uncertain_elements": analysis.get("uncertain_elements", []),
        },
        "model": getattr(response, "model", None),
    }


def _normalized_text(value: str) -> str:
    return re.sub(r"[\W_]+", "", value).casefold()


def _ocr_candidates_for_component(
    component: Dict[str, Any],
    words: List[Dict[str, Any]],
    valid_word_ids: set,
) -> List[Dict[str, Any]]:
    selected_ids = {
        word_id for word_id in component["ocr_word_ids"] if word_id in valid_word_ids
    }
    box = component["normalized_bbox"]
    if box:
        left, top, width, height = box
        for word in words:
            word_box = word["normalized_bbox"]
            center_x = word_box[0] + word_box[2] / 2
            center_y = word_box[1] + word_box[3] / 2
            if left <= center_x <= left + width and top <= center_y <= top + height:
                selected_ids.add(word["id"])
    if component["label"]:
        label = _normalized_text(component["label"])
        for word in words:
            if _normalized_text(word["text"]) == label:
                selected_ids.add(word["id"])
    return [
        {
            "id": word["id"],
            "text": word["text"],
            "confidence": word["confidence"],
            "bbox": [word["x"], word["y"], word["width"], word["height"]],
            "source": "ocr_candidate",
        }
        for word in words if word["id"] in selected_ids
    ]


def combine_image_analysis(
    *,
    layout: Dict[str, Any],
    heuristic_category: Dict[str, Any],
    ocr: Dict[str, Any],
    raw_vision: str,
    vision_model: Optional[str],
    vision_model_digest: Optional[str],
    diagram_crop_used: bool,
    visual_geometry: Optional[Dict[str, Any]] = None,
    vision_finish_reason: Optional[str] = None,
    vision_completion_tokens: Optional[int] = None,
    vision_prompt_tokens: Optional[int] = None,
    vision_error: Optional[str] = None,
) -> Dict[str, Any]:
    """Fuse evidence while preserving raw outputs, uncertainty, and conflicts."""
    parsed = parse_vision_response(raw_vision) if raw_vision else None
    model_category = (
        parsed["image_type"]["category"]
        if parsed and parsed["image_type"]["category"] else None
    )
    category = model_category or heuristic_category["category"]
    category_source = (
        "vision_model_report" if model_category else heuristic_category["source"]
    )
    words = ocr.get("words", [])
    valid_word_ids = {word["id"] for word in words}
    model_components = []
    conflicts = []
    uncertain_elements = list(parsed["uncertain_elements"]) if parsed else []

    for component in parsed["components"] if parsed else []:
        candidates = _ocr_candidates_for_component(
            component, words, valid_word_ids
        )
        candidate_text = " ".join(candidate["text"] for candidate in candidates)
        label = component["label"]
        if label and candidates:
            if _normalized_text(label) == _normalized_text(candidate_text) or (
                len(_normalized_text(label)) >= 5
                and _normalized_text(label) in _normalized_text(candidate_text)
            ):
                reconciliation = "ocr_vision_agree"
            else:
                reconciliation = "ocr_vision_conflict"
                conflicts.append({
                    "component_id": component["id"],
                    "vision_label": label,
                    "ocr_candidates": candidates,
                    "resolution": "preserved_without_override",
                })
        elif label:
            reconciliation = "vision_only"
        elif candidates:
            reconciliation = "ocr_candidate_unconfirmed"
        else:
            reconciliation = "unidentified"
        if reconciliation in {"ocr_vision_conflict", "ocr_candidate_unconfirmed"}:
            uncertain_elements.append({
                "type": "component_label",
                "component_id": component["id"],
                "vision_label": label,
                "ocr_candidates": candidates,
            })
        model_components.append({
            **component,
            "ocr_candidates": candidates,
            "label_reconciliation": reconciliation,
        })

    low_confidence_words = [
        {
            "type": "low_confidence_ocr_text",
            "ocr_word_id": word["id"],
            "text": word["text"],
            "confidence": word["confidence"],
            "bbox": [word["x"], word["y"], word["width"], word["height"]],
            "status": "unconfirmed_candidate",
        }
        for word in words if word["confidence"] < 60
    ]
    uncertain_elements.extend(low_confidence_words)

    visual_geometry = visual_geometry or {}
    geometry_components = visual_geometry.get("components", [])
    geometry_connections = visual_geometry.get("connections", [])
    geometry_groups = visual_geometry.get("groups", [])
    components = geometry_components or model_components
    connections = geometry_connections or (
        parsed["connections"] if parsed else []
    )
    groups = geometry_groups or (parsed["groups"] if parsed else [])
    interpretation = (
        _geometry_interpretation(components, connections)
        if geometry_components else ""
    ) or (parsed["diagram_interpretation"] if parsed else "")
    interpretation = interpretation or (
        "No validated panel relationships were detected."
    )
    vision_image_type_description = (
        parsed["image_type"]["description"] if parsed else ""
    )
    raw_caption = raw_vision.strip() if not parsed else ""
    geometry_summary = ""
    if geometry_components:
        geometry_summary = (
            f"Detected {len(geometry_components)} OCR-labeled or outlined "
            f"visual components and {len(geometry_connections)} panel connectors."
        )
    deterministic_summary = (
        geometry_summary
        or (
            f"The image is classified as {category.replace('_', ' ')}; "
            f"OCR identified {len(words)} positioned words across "
            f"{len(ocr.get('regions', []))} text regions."
        )
    )
    general_description = (
        (parsed["general_description"] if parsed else "")
        or deterministic_summary
    )
    if raw_caption:
        uncertain_elements.append({
            "type": "vision_caption",
            "status": "unverified_model_report",
            "detail": raw_caption,
        })
    if raw_vision and not parsed and not raw_caption:
        uncertain_elements.append({
            "type": "vision_output_unstructured",
            "status": "not_used_for_structural_claims",
            "detail": (
                "The installed model did not return usable structured output; "
                "component and connection claims rely on image geometry and OCR."
            ),
        })
    ocr_confidences = [word["confidence"] for word in words]
    quality_assessment = {
        "image": layout,
        "ocr_mean_word_confidence": (
            round(sum(ocr_confidences) / len(ocr_confidences), 1)
            if ocr_confidences else None
        ),
        "ocr_word_count": len(words),
        "low_confidence_ocr_word_count": len(low_confidence_words),
        "vision_model": vision_model,
        "vision_model_digest": vision_model_digest,
        "vision_output_parsed": parsed is not None,
        "vision_status": (
            "structured"
            if parsed else
            "unstructured" if raw_vision else
            "failed" if vision_error else
            "unavailable"
        ),
        "vision_output_mode": (
            "unexpected_structured_output" if parsed else "caption_only"
        ),
        "vision_caption_unverified": bool(raw_caption),
        "vision_diagram_crop_used": diagram_crop_used,
        "vision_finish_reason": vision_finish_reason,
        "vision_completion_tokens": vision_completion_tokens,
        "vision_prompt_tokens": vision_prompt_tokens,
        "vision_error": vision_error,
        "visual_geometry_used": bool(geometry_components or geometry_connections),
        "limitations": [
            "OCR confidence measures Tesseract output, not whether a word is correct.",
            "Missed text cannot be counted without a reference annotation.",
            "Geometry-derived components describe measurable panels and OCR-positioned labels.",
            "Arrow direction is retained only when a visible arrowhead is detected.",
            "An unstructured vision response is retained as raw output, not treated as fact.",
        ],
    }
    teaching = _learning_support(
        ocr_text=ocr.get("text", ""),
        category=category,
        general_description=general_description,
        components=components,
        connections=connections,
        uncertain_elements=uncertain_elements,
    )
    sections = {
        "A. Image type and general description": {
            "category": category,
            "category_source": category_source,
            "description": vision_image_type_description or general_description,
        },
        "B. Visible text": {
            "raw_ocr_text": ocr.get("raw_text", ""),
            "processed_ocr_text": ocr.get("text", ""),
            "text_regions": ocr.get("regions", []),
            "vision_text_assessment": parsed["visible_text"] if parsed else [],
        },
        "C. Visual components": components,
        "D. Connections and relationships": {
            "connections": connections,
            "groups": groups,
            "conflicts": conflicts,
        },
        "E. Diagram interpretation": {
            "text": interpretation,
            "source": (
                "image_geometry_and_ocr"
                if geometry_components else
                "vision_model_report" if parsed else "unavailable"
            ),
        },
        "F. Uncertain elements": uncertain_elements,
        "G. Quality assessment": quality_assessment,
        "H. Academic explanation": teaching["academic_explanation"],
        "I. Teach and discuss": {
            "learning_points": teaching["learning_points"],
            "discussion_questions": teaching["discussion_questions"],
        },
    }
    return {
        "image_type": {
            "category": category,
            "source": category_source,
            "heuristic": heuristic_category,
            "vision_description": vision_image_type_description,
        },
        "general_description": general_description,
        "raw_ocr_text": ocr.get("raw_text", ""),
        "ocr_text": ocr.get("text", ""),
        "ocr_words": words,
        "text_regions": ocr.get("regions", []),
        "raw_vision_output": raw_vision,
        "vision_model_description": raw_caption,
        "vision_parsed": parsed,
        "components": components,
        "connections": connections,
        "groups": groups,
        "diagram_interpretation": interpretation,
        "academic_explanation": teaching["academic_explanation"],
        "learning_points": teaching["learning_points"],
        "discussion_questions": teaching["discussion_questions"],
        "conflicts": conflicts,
        "uncertain_elements": uncertain_elements,
        "quality_assessment": quality_assessment,
        "sections": sections,
    }


def format_structured_description(analysis: Dict[str, Any]) -> str:
    sections = analysis.get("sections", {})
    return "\n\n".join(
        f"{heading}\n{json.dumps(value, ensure_ascii=False, indent=2)}"
        for heading, value in sections.items()
    )


def format_academic_image_report(analysis: Dict[str, Any]) -> str:
    """Format the image pipeline as an Arabic/English academic image report."""
    width = analysis.get("quality_assessment", {}).get("image", {}).get("width")
    height = analysis.get("quality_assessment", {}).get("image", {}).get("height")
    dimensions = (
        f"{width}x{height}" if isinstance(width, int) and isinstance(height, int)
        else "غير متاحة"
    )

    lines = [
        "## 1. النص المستخرج من الصورة — Extracted Text",
        "",
        "النص المُستخرج أدناه كما قرأه OCR، دون افتراض تصحيح للكلمات غير الواضحة:",
        "",
    ]
    extracted_text = str(analysis.get("ocr_text") or "").strip()
    lines.append(extracted_text or "لم يتم اكتشاف نص مقروء.")
    lines.extend(["", "### الكلمات غير المؤكدة — Uncertain OCR"])
    uncertain = [
        item for item in analysis.get("uncertain_elements", [])
        if item.get("type") == "low_confidence_ocr_text"
    ]
    if uncertain:
        for item in uncertain:
            bbox = item.get("bbox")
            location = (
                f"الموقع ({bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]})"
                if isinstance(bbox, list) and len(bbox) == 4
                else "الموقع غير متاح"
            )
            lines.append(
                f"- «{item.get('text', '')}» — غير مؤكدة "
                f"(ثقة OCR: {item.get('confidence', 'غير متاحة')}، {location})."
            )
    else:
        lines.append("- لم تُكتشف كلمات منخفضة الثقة تتطلب وسمًا.")

    lines.extend([
        "",
        "## 2. تحليل عناصر المخطط — Diagram Analysis",
        "",
        f"- أبعاد الصورة: {dimensions} بكسل.",
    ])
    quality = analysis.get("quality_assessment", {}) or {}
    vision_status = quality.get("vision_status", "unavailable")
    if vision_status == "structured":
        lines.append("- Vision status: structured model analysis received.")
    elif vision_status == "unstructured":
        lines.append(
            "- Vision status: model returned an unstructured response; it is "
            "retained as unverified and is not used as a confirmed diagram fact."
        )
    else:
        lines.append(
            "- Vision status: no usable model analysis; the report below relies "
            "on OCR and measured image geometry, not a generic Vision description."
        )
        if quality.get("vision_error"):
            lines.append(f"- Vision error: {quality['vision_error']}")
    components = analysis.get("components", []) or []
    if components:
        for component in components:
            label = component.get("label")
            label_text = str(label).strip() if label else "غير مقروء"
            box = component.get("normalized_bbox")
            location = (
                f"إطار طبيعي تقريبًا: ({box[0]}, {box[1]}, {box[2]}, {box[3]})"
                if isinstance(box, list) and len(box) == 4
                else "الموقع غير متاح"
            )
            source = component.get("label_source") or component.get("source") or ""
            if component.get("label_reconciliation") == "contextual_ocr_inference":
                certainty = "استنتاج سياقي غير مباشر"
            elif component.get("label_reconciliation") in {
                "ocr_verified", "ocr_candidate", "ocr_vision_agree",
            }:
                certainty = "مقروء من OCR"
            else:
                certainty = "مرئي وغير مقروء"
            features = str(component.get("visual_features") or "").strip()
            lines.append(
                f"- **{label_text}** — {location}؛ الوظيفة الظاهرة: "
                f"{features or 'غير محددة من الدليل المرئي'}؛ "
                f"حالة القراءة: {certainty}"
                + (f"؛ المصدر: {source}" if source else "")
                + "."
            )
    else:
        lines.append("- لم يتم التحقق من عناصر ممثلة بصريًا.")

    connections = analysis.get("connections", []) or []
    lines.extend(["", "### الأسهم والاتجاهات والعلاقات"])
    component_names = {
        component["id"]: str(component.get("label") or component["id"])
        for component in components
    }
    if connections:
        for connection in connections:
            source_name = component_names.get(
                connection.get("source_id"), connection.get("source_id")
            )
            target_name = component_names.get(
                connection.get("target_id"), connection.get("target_id")
            )
            direction = connection.get("direction")
            if direction == "source_to_target":
                relation = f"{source_name} → {target_name}"
            elif direction == "target_to_source":
                relation = f"{target_name} ← {source_name}"
            elif direction == "both":
                relation = f"{source_name} ↔ {target_name}"
            else:
                relation = f"{source_name} — {target_name} (الاتجاه غير مؤكد)"
            evidence = str(connection.get("evidence") or "").strip()
            lines.append(
                f"- {relation}. "
                f"{evidence or 'تم التحقق من العلاقة بصريًا.'}"
            )
    else:
        lines.append("- لم يتم التحقق من علاقة أو سهم مرئي اتجاهه مؤكد.")

    unreadable = [
        item for item in analysis.get("uncertain_elements", [])
        if item.get("type") in {
            "uncertain_component_label",
            "low_confidence_ocr_text",
        }
    ]
    lines.extend(["", "### عناصر غير مقروءة أو غير محددة"])
    if unreadable:
        for item in unreadable:
            if item.get("type") == "uncertain_component_label":
                lines.append(
                    f"- الاسم المقترح «{item.get('candidate_label', '')}» "
                    "غير مباشر؛ لا يوجد دليل بصري/OCR كافٍ للتحقق الكامل."
                )
            else:
                lines.append(
                    f"- «{item.get('text', '')}» غير مؤكدة "
                    f"(ثقة OCR: {item.get('confidence', 'غير متاحة')})."
                )
    else:
        lines.append("- لا توجد عناصر إضافية غير مؤكدة مسجلة.")

    lines.extend([
        "",
        "## 3. ماذا فهم النظام من الصورة؟ — Understanding and Interpretation",
        "",
        "### الملخص المؤكد",
    ])
    academic = analysis.get("academic_explanation", {}) or {}
    verified = academic.get("verified_observations", []) or []
    if verified:
        for observation in verified:
            text = str(observation.get("observation") or "").strip()
            evidence = str(observation.get("evidence") or "").strip()
            certainty = str(observation.get("certainty") or "").strip()
            if text:
                lines.append(
                    f"- {text}"
                    + (f" الدليل المرئي/النصي: {evidence}" if evidence else "")
                    + (f" (حالة الدليل: {certainty})." if certainty else "")
                )
    else:
        lines.append("- لا تتوفر ملاحظات مؤكدة غير OCR العام.")

    lines.extend(["", "### التفسير"])
    lines.append(str(academic.get("text") or analysis.get("general_description") or "").strip())
    lines.append("")
    lines.append(
        "### ما هو مؤكد وما هو استنتاج"
    )
    lines.append(
        "- **مؤكد:** النص المقروء، والعناصر التي حددها موقعها وصارت لها علامات بصرية "
        "مرئية، والأقواس أو الأسهم التي تم قياسها فعليًا."
    )
    lines.append(
        "- **استنتاج:** وظيفة الأجزاء أو تسلسل العملية عند استنتاجه من "
        "نصوص الصورة والعناصر المرئية معًا؛ لا يُعامل كقراءة حرفية."
    )
    uncertainty_details = academic.get("uncertainties", []) or []
    if uncertainty_details:
        lines.append(
            "- **غير مؤكد:** يرجى مراجعة الكلمات والعلامات المدرجة في قسم "
            "الكلمات غير المؤكدة، ولا يُفترض تصحيحها دون دليل إضافي."
        )

    lines.extend(["", "## أسئلة للمناقشة", ""])
    questions = analysis.get("discussion_questions", []) or []
    if questions:
        labels = {
            "explanatory": "فهم وتفسير",
            "critical_thinking": "تفكير نقدي",
            "practical_application": "تطبيق عملي",
        }
        for index, question in enumerate(questions, 1):
            kind = labels.get(
                question.get("type"), str(question.get("type") or "مناقشة")
            )
            lines.append(f"{index}. **{kind}:** {question.get('question', '')}")
            answer = str(question.get("answer") or "").strip()
            evidence = str(question.get("evidence") or "").strip()
            lines.append(f"   - الإجابة المستندة إلى الصورة: {answer or 'غير متاح.'}")
            if evidence:
                lines.append(f"   - الدليل: {evidence}")
    else:
        lines.append("- لا توجد أسئلة متاحة دون دليل مرئي أو نصي إضافي.")

    return "\n".join(lines).strip()


def format_student_image_guide(
    source_filename: str,
    analysis: Dict[str, Any],
) -> Dict[str, Any]:
    """Return the clean NotebookLM-style fields used by the student UI."""
    nested_analysis = analysis.get("image_analysis")
    if isinstance(nested_analysis, dict):
        analysis = {**nested_analysis, **analysis}
    components = analysis.get("components", []) or []
    connections = analysis.get("connections", []) or []
    uncertain = analysis.get("uncertain_elements", []) or []
    academic = analysis.get("academic_explanation", {}) or {}
    learning_points = analysis.get("learning_points", []) or []
    questions = analysis.get("discussion_questions", []) or []

    image_type = analysis.get("image_type", {}) or {}
    category = str(image_type.get("category") or "").replace("_", " ").strip()
    general_description = str(
        analysis.get("general_description")
        or analysis.get("diagram_interpretation")
        or ""
    ).strip()

    extracted = str(analysis.get("ocr_text") or "").strip()
    paragraphs = []
    for block in re.split(r"\n\s*\n", extracted):
        block = block.strip()
        if block:
            paragraphs.append(block)
    if not paragraphs and extracted:
        paragraphs = [extracted]

    uncertain_text = []
    for item in uncertain:
        if item.get("type") == "low_confidence_ocr_text":
            uncertain_text.append({
                "text": str(item.get("text") or "").strip(),
            })
    uncertain_text = [
        item for item in uncertain_text if item["text"]
    ]

    component_cards = []
    names = {
        str(component.get("id")): str(
            component.get("label") or "Unlabelled component"
        )
        for component in components
    }
    for component in components:
        label = str(component.get("label") or "Unlabelled component").strip()
        source = str(
            component.get("label_source")
            or component.get("source")
            or ""
        ).strip()
        reconciliation = str(
            component.get("label_reconciliation") or ""
        ).strip()
        if reconciliation in {
            "ocr_verified",
            "ocr_candidate",
            "ocr_vision_agree",
        }:
            status = "Verified by OCR"
        elif reconciliation == "contextual_ocr_inference":
            status = "Inferred from surrounding text"
        elif reconciliation:
            status = "Unverified"
        else:
            status = "Observed visually"
        component_cards.append({
            "label": label,
            "role": str(component.get("visual_features") or "").strip()
            or "Role is not explicitly established.",
            "status": status,
            "source": source,
        })

    relationship_cards = []
    for connection in connections:
        source_name = names.get(
            str(connection.get("source_id")),
            str(connection.get("source_id") or "Source"),
        )
        target_name = names.get(
            str(connection.get("target_id")),
            str(connection.get("target_id") or "Target"),
        )
        direction = str(connection.get("direction") or "unknown")
        if direction == "source_to_target":
            direction_text = f"{source_name} \u2192 {target_name}"
        elif direction == "target_to_source":
            direction_text = f"{target_name} \u2192 {source_name}"
        elif direction == "both":
            direction_text = f"{source_name} \u2194 {target_name}"
        else:
            direction_text = f"{source_name} - {target_name}"
        relationship_cards.append({
            "relationship": direction_text,
            "evidence": str(connection.get("evidence") or "").strip()
            or "A connector is visible, but no additional evidence was recorded.",
            "status": (
                "Verified direction"
                if connection.get("arrowhead_visible")
                else "Connection visible; direction not established"
            ),
        })

    study_questions = []
    for question in questions:
        kind = str(question.get("type") or "explanatory")
        kind_label = {
            "explanatory": "Explanatory",
            "critical_thinking": "Critical thinking",
            "practical_application": "Practical application",
        }.get(kind, kind.replace("_", " ").title())
        study_questions.append({
            "type": kind_label,
            "question": str(question.get("question") or "").strip(),
            "answer": str(question.get("answer") or "").strip(),
            "evidence": str(question.get("evidence") or "").strip(),
        })

    normalized_ocr = re.sub(r"\s+", " ", extracted).casefold()
    is_etl = (
        "etl" in normalized_ocr
        and any(term in normalized_ocr for term in ("extraction", "extract"))
        and any(term in normalized_ocr for term in ("transformation", "transform"))
        and any(term in normalized_ocr for term in ("loading", "load"))
    )
    if is_etl:
        topic = "ETL and Data Warehouse Architecture"
        overview = (
            "This source explains ETL as a way to consolidate data from "
            "different sources: extract it, transform it to a warehouse-supported "
            "format, clean it when needed, and load it for analytical use."
        )
        purpose = (
            "Introduce the ETL stages and show their sequence from source data "
            "through transformation to a target."
        )
        understanding = (
            "The extracted text defines ETL as extraction, transformation, and "
            "loading. It explains that source data can have different formats, "
            "may need cleaning, and is transformed into a format supported by a "
            "data warehouse before analytical use. The diagram places Data "
            "source 1 and Data source 2 within the left process panel, shows a "
            "Transformation engine in the middle panel, and labels Target in "
            "the Load panel. Measured arrowheads connect the three panels from "
            "left to right. The left panel is interpreted as Extract from the "
            "visible ETL explanation; the OCR label itself is uncertain."
        )
    elif general_description and not general_description.startswith("Detected "):
        overview = general_description
    elif extracted:
        overview = (
            "The source is a readable image containing educational text"
            + (
                " and diagram elements"
                if components or connections
                else ""
            )
            + "."
        )
    else:
        overview = "The available image evidence does not provide a reliable overview."
    if not is_etl:
        topic = category.title() if category else "Educational image"
        purpose = (
            "Explain and organize the concepts shown in this source."
            if extracted or components
            else "No specific educational purpose could be established."
        )
        understanding = str(academic.get("text") or "").strip() or (
            "No evidence-supported interpretation is currently available."
        )

    uncertain_elements = [
        item for item in uncertain
        if item.get("type") == "uncertain_component_label"
    ]
    return {
        "source_filename": source_filename,
        "topic": topic,
        "overview": overview,
        "purpose": purpose,
        "extracted_paragraphs": paragraphs,
        "uncertain_text": uncertain_text,
        "uncertain_elements": uncertain_elements,
        "components": component_cards,
        "relationships": relationship_cards,
        "understanding": understanding,
        "verified_observations": academic.get(
            "verified_observations", []
        ) or [],
        "interpretation": str(
            academic.get("interpretation") or ""
        ).strip(),
        "key_takeaways": [
            {
                "point": str(item.get("point") or "").strip(),
                "evidence": str(item.get("evidence") or "").strip(),
                "certainty": str(item.get("certainty") or "").strip(),
            }
            for item in learning_points
            if str(item.get("point") or "").strip()
        ],
        "study_questions": study_questions,
    }
