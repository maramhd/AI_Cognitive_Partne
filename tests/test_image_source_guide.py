from ui.image_source_guide import format_legacy_image_report


def test_legacy_report_restores_ocr_and_vision_sections_from_analysis_metadata():
    report = format_legacy_image_report(
        "ETL.png",
        {
            "image_width": 1366,
            "image_height": 768,
            "image_mode": "RGBA",
            "ocr_text": "Architectures and data warehouses",
            "raw_vision_output": "A slide with an ETL diagram.",
            "visual_description": "Structured explanation that should not replace raw vision.",
        },
    )

    assert report.startswith("[Image: ETL.png]\nDimensions: 1366x768, Mode: RGBA")
    assert "\nOCR Text:\nArchitectures and data warehouses\n" in report
    assert "\nVisual Description:\nA slide with an ETL diagram." in report
    assert "Structured explanation" not in report


def test_legacy_report_uses_nested_analysis_and_marks_unavailable_fields():
    report = format_legacy_image_report(
        "diagram.png",
        {
            "image_analysis": {
                "ocr_text": "Source -> Target",
                "width": 640,
                "height": 480,
                "general_description": "A two-stage process.",
            },
        },
    )

    assert "[Image: diagram.png]" in report
    assert "Dimensions: 640x480, Mode: Unavailable" in report
    assert "OCR Text:\nSource -> Target" in report
    assert "Visual Description:\nA two-stage process." in report
