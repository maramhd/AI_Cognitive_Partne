from PIL import Image, ImageDraw

from src.image_processing.image_analysis import (
    analyze_diagram_geometry,
    analyze_image_layout,
    classify_image,
    detect_diagram_panels,
    ocr_strategy_for_category,
    segment_ocr_regions,
)


def test_layout_analysis_classifies_a_landscape_slide_without_a_model():
    image = Image.new("RGB", (1280, 720), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 50), "Educational slide title", fill="black")
    draw.text((60, 130), "A paragraph of readable slide content.", fill="black")
    for x in (350, 570, 790):
        draw.rectangle((x, 400, x + 150, 650), outline="#5599ee", width=3)

    layout = analyze_image_layout(image)
    classification = classify_image(layout)

    assert layout["width"] == 1280
    assert layout["height"] == 720
    assert layout["orientation"] == "landscape"
    assert 0 <= layout["edge_density"] <= 1
    assert classification["category"] == "educational_slide"
    assert classification["source"] == "image_layout_heuristic"


def test_ocr_region_segmentation_keeps_coordinates_and_small_labels():
    words = [
        {
            "text": f"word{index}",
            "confidence": 92.0,
            "x": index * 45,
            "y": 100,
            "width": 40,
            "height": 14,
        }
        for index in range(6)
    ] + [
        {
            "text": f"next{index}",
            "confidence": 92.0,
            "x": index * 45,
            "y": 125,
            "width": 40,
            "height": 14,
        }
        for index in range(5)
    ] + [
        {
            "text": "Stage",
            "confidence": 55.0,
            "x": 600,
            "y": 500,
            "width": 26,
            "height": 8,
        }
    ]

    segmented = segment_ocr_regions(words, (1280, 720))

    assert segmented["words"][0]["id"] == "ocr-0001"
    assert segmented["words"][0]["normalized_bbox"] == [0.0, 0.1389, 0.0312, 0.0194]
    assert any(region["type"] == "paragraph" for region in segmented["regions"])
    label = next(
        region for region in segmented["regions"]
        if region["type"] == "small_label"
    )
    assert label["text"] == "Stage"
    assert label["mean_ocr_confidence"] == 55.0
    assert label["normalized_bbox"][0] > 0.4


def test_ocr_strategy_adapts_to_preliminary_category():
    assert ocr_strategy_for_category("educational_slide") == {
        "full_page_psm": [3, 6],
        "sparse_full_page": False,
        "diagram_crop": True,
    }
    assert ocr_strategy_for_category("table") == {
        "full_page_psm": [3, 6],
        "sparse_full_page": True,
        "diagram_crop": False,
    }
    assert ocr_strategy_for_category("general_image") == {
        "full_page_psm": [3],
        "sparse_full_page": False,
        "diagram_crop": False,
    }


def test_three_labeled_panels_are_not_misclassified_as_a_table():
    layout = {
        "aspect_ratio": 2.4,
        "light_background_ratio": 0.9,
        "orientation": "landscape",
        "possible_grid": True,
    }
    regions = [
        {"line_ids": ["line-1"]},
        {"line_ids": ["line-2"]},
        {"line_ids": ["line-3"]},
    ]
    panels = [
        {"x": 0, "y": 0, "width": 100, "height": 200},
        {"x": 120, "y": 0, "width": 100, "height": 200},
        {"x": 240, "y": 0, "width": 100, "height": 200},
    ]

    classification = classify_image(layout, regions, panels)

    assert classification["category"] == "flowchart_process_diagram"


def test_visual_geometry_finds_panels_and_only_directed_arrowheads():
    image = Image.new("RGB", (500, 300), "white")
    draw = ImageDraw.Draw(image)
    boxes = [(40, 60, 150, 240), (180, 60, 290, 240), (320, 60, 430, 240)]
    for box in boxes:
        draw.rectangle(box, outline="#9ac5fc", width=3)
    for start, end in ((150, 180), (290, 320)):
        draw.line((start + 1, 150, end - 3, 150), fill="#afafaf", width=4)
        draw.polygon(
            [(end - 1, 150), (end - 9, 144), (end - 9, 156)],
            fill="#afafaf",
        )
    labels = ("Extract", "Transform", "Load")
    lines = []
    for index, (label, box) in enumerate(zip(labels, boxes), 1):
        x1, y1, _, _ = box
        word = {
            "id": f"ocr-{index:04d}",
            "text": label,
            "confidence": 95.0,
            "x": x1 + 20,
            "y": y1 + 10,
            "width": 60,
            "height": 14,
        }
        lines.append({
            "id": f"line-{index:04d}",
            "text": label,
            "words": [word],
        })

    panels = detect_diagram_panels(image)
    analysis = analyze_diagram_geometry(
        image, panels, lines, "ETL extraction transformation loading"
    )

    assert len(panels) == 3
    assert [item["label"] for item in analysis["components"]] == list(labels)
    assert len(analysis["connections"]) == 2
    assert all(
        item["direction"] == "source_to_target"
        and item["arrowhead_visible"]
        for item in analysis["connections"]
    )


def test_visual_geometry_detects_multicolor_panels_and_dark_arrows():
    image = Image.new("RGB", (1000, 420), "white")
    draw = ImageDraw.Draw(image)
    boxes = [(15, 20, 310, 310), (345, 20, 650, 310), (685, 20, 980, 310)]
    colors = ("#2b83c6", "#b86400", "#579a4c")
    for box, color in zip(boxes, colors):
        draw.rectangle(box, outline=color, width=4)
    for start, end in ((310, 345), (650, 685)):
        middle = 165
        draw.line((start + 2, middle, end - 8, middle), fill="#171717", width=5)
        draw.polygon(
            [(end - 2, middle), (end - 12, middle - 7), (end - 12, middle + 7)],
            fill="#171717",
        )

    panels = detect_diagram_panels(image)
    analysis = analyze_diagram_geometry(
        image,
        panels,
        [],
        "1. BEFORE CLASS 2. DURING CLASS 3. AFTER CLASS",
    )

    assert len(panels) == 3
    assert [item["label"] for item in analysis["components"]] == [
        "1. BEFORE CLASS",
        "2. DURING CLASS",
        "3. AFTER CLASS",
    ]
    assert all(
        item["label_source"] == "contextual_ocr_inference"
        for item in analysis["components"]
    )
    assert len(analysis["connections"]) == 2
    assert all(
        connection["direction"] == "source_to_target"
        for connection in analysis["connections"]
    )
