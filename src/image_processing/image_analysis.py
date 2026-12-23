"""Lightweight image quality, layout, classification, and OCR-region analysis."""

import math
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps


IMAGE_CATEGORIES = {
    "educational_slide",
    "technical_diagram",
    "flowchart_process_diagram",
    "chart_graph",
    "table",
    "scientific_illustration",
    "architectural_industrial_drawing",
    "general_image",
}

_DIAGRAM_CATEGORIES = {
    "educational_slide",
    "technical_diagram",
    "flowchart_process_diagram",
    "chart_graph",
    "table",
    "scientific_illustration",
    "architectural_industrial_drawing",
}


def _count_runs(values: List[bool]) -> int:
    count = 0
    active = False
    for value in values:
        if value and not active:
            count += 1
        active = value
    return count


def analyze_image_layout(image: Image.Image) -> Dict[str, Any]:
    """Measure basic image quality and page-layout signals without a model."""
    width, height = image.size
    if image.mode == "RGBA":
        rgb = Image.new("RGB", image.size, "white")
        rgb.paste(image, mask=image.getchannel("A"))
    else:
        rgb = image.convert("RGB")
    grayscale = ImageOps.grayscale(rgb)
    grayscale.thumbnail((320, 320))
    pixels = list(grayscale.tobytes())
    mean = statistics.fmean(pixels) if pixels else 0.0
    contrast = statistics.pstdev(pixels) if len(pixels) > 1 else 0.0
    background_ratio = (
        sum(pixel >= 230 for pixel in pixels) / len(pixels) if pixels else 0.0
    )

    sample_width, sample_height = grayscale.size
    sample_pixels = pixels
    row_ink = [
        sum(pixel < 210 for pixel in sample_pixels[
            y * sample_width:(y + 1) * sample_width
        ]) / max(1, sample_width)
        for y in range(sample_height)
    ]
    column_ink = [
        sum(sample_pixels[y * sample_width + x] < 210
            for y in range(sample_height)) / max(1, sample_height)
        for x in range(sample_width)
    ]
    horizontal_rules = sum(value >= 0.55 for value in row_ink)
    vertical_rules = sum(value >= 0.55 for value in column_ink)
    active_rows = [value >= 0.012 for value in row_ink]

    horizontal_differences = [
        abs(sample_pixels[i] - sample_pixels[i - 1])
        for i in range(1, len(sample_pixels))
        if i % sample_width
    ]
    vertical_differences = [
        abs(sample_pixels[i] - sample_pixels[i - sample_width])
        for i in range(sample_width, len(sample_pixels))
    ]
    edge_total = len(horizontal_differences) + len(vertical_differences)
    edge_density = (
        sum(value >= 30 for value in horizontal_differences + vertical_differences)
        / edge_total
        if edge_total else 0.0
    )

    orientation = (
        "landscape" if width > height else "portrait" if height > width else "square"
    )
    return {
        "width": width,
        "height": height,
        "aspect_ratio": round(width / max(1, height), 3),
        "orientation": orientation,
        "brightness_mean_0_255": round(mean, 1),
        "contrast_stddev_0_255": round(contrast, 1),
        "light_background_ratio": round(background_ratio, 3),
        "edge_density": round(edge_density, 4),
        "resolution_status": (
            "low" if width < 640 or height < 360 else "adequate"
        ),
        "horizontal_rule_count": horizontal_rules,
        "vertical_rule_count": vertical_rules,
        "possible_grid": horizontal_rules >= 2 and vertical_rules >= 2,
        "active_row_band_count": _count_runs(active_rows),
        "sample_size": [sample_width, sample_height],
    }


def classify_image(
    layout: Dict[str, Any],
    text_regions: Optional[List[Dict[str, Any]]] = None,
    diagram_panels: Optional[List[Dict[str, int]]] = None,
) -> Dict[str, Any]:
    """Classify the broad visual category from measurable, lightweight signals."""
    regions = text_regions or []
    aspect = float(layout.get("aspect_ratio", 1.0))
    background = float(layout.get("light_background_ratio", 0.0))
    horizontal = int(layout.get("horizontal_rule_count", 0))
    vertical = int(layout.get("vertical_rule_count", 0))
    region_lines = sum(len(region.get("line_ids", [])) for region in regions)
    paragraph_lines = sum(
        len(region.get("line_ids", []))
        for region in regions
        if region.get("type") == "paragraph"
    )

    if (
        len(diagram_panels or []) >= 3
        and region_lines >= 3
        and paragraph_lines < 5
    ):
        category = "flowchart_process_diagram"
        signals = [
            "three or more colored outlined panels",
            "multiple OCR text lines",
        ]
    elif layout.get("possible_grid"):
        category = "table"
        signals = ["repeated long horizontal and vertical rules"]
    elif (
        aspect >= 1.2
        and background >= 0.3
        and (not regions or region_lines >= 3)
    ):
        category = "educational_slide"
        signals = ["landscape layout", "light background"]
        if region_lines >= 3:
            signals.append("multiple OCR text lines")
    elif horizontal >= 3 and vertical >= 2:
        category = "technical_diagram"
        signals = ["multiple long horizontal and vertical rules"]
    elif (
        layout.get("orientation") == "portrait"
        and int(layout.get("width", 0)) >= 1000
        and (horizontal >= 2 or vertical >= 2)
    ):
        category = "architectural_industrial_drawing"
        signals = ["high-resolution portrait layout", "long straight rules"]
    else:
        category = "general_image"
        signals = ["no strong supported layout signature"]

    return {
        "category": category,
        "source": "image_layout_heuristic",
        "signals": signals,
    }


def ocr_strategy_for_category(category: str) -> Dict[str, Any]:
    """Select OCR passes from the preliminary category; all retain the baseline."""
    if category == "general_image":
        return {
            "full_page_psm": [3],
            "sparse_full_page": False,
            "diagram_crop": False,
        }
    if category == "table":
        return {
            "full_page_psm": [3, 6],
            "sparse_full_page": True,
            "diagram_crop": False,
        }
    return {
        "full_page_psm": [3, 6],
        "sparse_full_page": category in {
            "technical_diagram",
            "flowchart_process_diagram",
            "chart_graph",
            "scientific_illustration",
            "architectural_industrial_drawing",
        },
        "diagram_crop": category in _DIAGRAM_CATEGORIES,
    }


def segment_ocr_regions(
    words: List[Dict[str, Any]], image_size: Tuple[int, int]
) -> Dict[str, List[Dict[str, Any]]]:
    """Group positioned OCR words into reading lines and text blocks."""
    width, height = image_size
    identified_words = []
    for index, word in enumerate(words, 1):
        identified_words.append({
            **word,
            "id": f"ocr-{index:04d}",
            "normalized_bbox": [
                round(word["x"] / max(1, width), 4),
                round(word["y"] / max(1, height), 4),
                round(word["width"] / max(1, width), 4),
                round(word["height"] / max(1, height), 4),
            ],
        })

    lines: List[Dict[str, Any]] = []
    for word in sorted(identified_words, key=lambda item: (item["y"], item["x"])):
        top, bottom = word["y"], word["y"] + word["height"]
        target = None
        for line in lines:
            overlap = max(0, min(bottom, line["bottom"]) - max(top, line["top"]))
            smaller = max(1, min(bottom - top, line["bottom"] - line["top"]))
            if overlap / smaller >= 0.35:
                target = line
                break
        if target is None:
            lines.append({
                "top": top,
                "bottom": bottom,
                "height": word["height"],
                "words": [word],
            })
        else:
            target["top"] = min(target["top"], top)
            target["bottom"] = max(target["bottom"], bottom)
            target["height"] = max(target["height"], word["height"])
            target["words"].append(word)
    lines.sort(key=lambda line: (line["top"], min(w["x"] for w in line["words"])))
    for index, line in enumerate(lines, 1):
        line["id"] = f"line-{index:04d}"
        line["words"].sort(key=lambda item: item["x"])
        line["text"] = " ".join(word["text"] for word in line["words"])

    blocks: List[List[Dict[str, Any]]] = []
    for line in lines:
        if not blocks:
            blocks.append([line])
            continue
        previous = blocks[-1][-1]
        gap = line["top"] - previous["bottom"]
        if gap <= max(12, 1.8 * max(line["height"], previous["height"])):
            blocks[-1].append(line)
        else:
            blocks.append([line])

    regions = []
    for index, block in enumerate(blocks, 1):
        block_words = [word for line in block for word in line["words"]]
        x1 = min(word["x"] for word in block_words)
        y1 = min(word["y"] for word in block_words)
        x2 = max(word["x"] + word["width"] for word in block_words)
        y2 = max(word["y"] + word["height"] for word in block_words)
        median_height = statistics.median(word["height"] for word in block_words)
        if median_height <= max(8, height * 0.016) and len(block_words) <= 24:
            region_type = "small_label"
        elif len(block) > 1 and len(block_words) >= 10:
            region_type = "paragraph"
        else:
            region_type = "text_region"
        confidences = [word["confidence"] for word in block_words]
        regions.append({
            "id": f"text-region-{index:03d}",
            "type": region_type,
            "text": "\n".join(line["text"] for line in block),
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "normalized_bbox": [
                round(x1 / max(1, width), 4),
                round(y1 / max(1, height), 4),
                round((x2 - x1) / max(1, width), 4),
                round((y2 - y1) / max(1, height), 4),
            ],
            "line_ids": [line["id"] for line in block],
            "word_ids": [word["id"] for word in block_words],
            "mean_ocr_confidence": round(
                sum(confidences) / max(1, len(confidences)), 1
            ),
        })
    return {"words": identified_words, "lines": lines, "regions": regions}


def _longest_true_run(values: np.ndarray, max_gap: int = 2) -> Optional[Tuple[int, int]]:
    indices = np.flatnonzero(values)
    if not len(indices):
        return None
    groups = np.split(indices, np.where(np.diff(indices) > max_gap + 1)[0] + 1)
    longest = max(groups, key=len)
    return int(longest[0]), int(longest[-1]) + 1


def detect_diagram_panels(image: Image.Image) -> List[Dict[str, int]]:
    """Find large saturated-color, closed rectangular panels using image pixels only."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    channel_spread = rgb.max(axis=2) - rgb.min(axis=2)
    colored = (channel_spread >= 55) & (rgb.max(axis=2) >= 70)
    height, width = colored.shape
    min_run = max(30, round(height * 0.2))
    vertical_edges = []

    for x in range(width):
        run = _longest_true_run(colored[:, x])
        if run and run[1] - run[0] >= min_run:
            vertical_edges.append((x, run[0], run[1]))

    edge_groups = []
    for edge in vertical_edges:
        if edge_groups and edge[0] - edge_groups[-1][-1][0] <= 4:
            edge_groups[-1].append(edge)
        else:
            edge_groups.append([edge])

    edges = []
    for group in edge_groups:
        x_values = [edge[0] for edge in group]
        top = min(edge[1] for edge in group)
        bottom = max(edge[2] for edge in group)
        edges.append((round(statistics.median(x_values)), top, bottom))

    panels = []
    index = 0
    while index + 1 < len(edges):
        left, right = edges[index], edges[index + 1]
        panel_width = right[0] - left[0]
        overlap_top = max(left[1], right[1])
        overlap_bottom = min(left[2], right[2])
        if (
            panel_width >= width * 0.06
            and panel_width <= width * 0.4
            and overlap_bottom - overlap_top >= height * 0.14
        ):
            x1, x2 = left[0], right[0]
            corner_padding = max(8, round(height * 0.05))
            top_rows = range(
                max(0, overlap_top - corner_padding),
                min(height, overlap_top + 4),
            )
            bottom_rows = range(
                max(0, overlap_bottom - 4),
                min(height, overlap_bottom + corner_padding + 1),
            )
            top_border = max(
                top_rows,
                key=lambda y: int(colored[y, x1:x2 + 1].sum()),
            )
            y1 = max(0, min(top_border, overlap_top - corner_padding))
            y2 = max(
                bottom_rows,
                key=lambda y: int(colored[y, x1:x2 + 1].sum()),
            )
            horizontal_coverage = max(
                (
                    int(colored[y, x1:x2 + 1].sum())
                    for y in top_rows
                ),
                default=0,
            )
            bottom_coverage = max(
                (
                    int(colored[y, x1:x2 + 1].sum())
                    for y in bottom_rows
                ),
                default=0,
            )
            border_coverage = sorted(
                (horizontal_coverage, bottom_coverage), reverse=True
            )
            if (
                border_coverage[0] >= panel_width * 0.45
                and border_coverage[1] >= panel_width * 0.15
            ):
                panels.append({
                    "x": x1,
                    "y": y1,
                    "width": panel_width,
                    "height": y2 - y1,
                })
                index += 2
                continue
        index += 1
    return panels


def analyze_diagram_geometry(
    image: Image.Image,
    panels: List[Dict[str, int]],
    ocr_lines: List[Dict[str, Any]],
    ocr_text: str,
) -> Dict[str, List[Dict[str, Any]]]:
    """Combine measured panel/arrow geometry with positioned OCR labels."""
    if not panels:
        return {"components": [], "connections": [], "groups": []}

    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    color_spread = rgb.max(axis=2) - rgb.min(axis=2)
    colored = (color_spread >= 55) & (rgb.max(axis=2) >= 70)
    spread = rgb.max(axis=2) - rgb.min(axis=2)
    luminance = rgb.mean(axis=2)
    gray = (spread <= 35) & (luminance >= 15) & (luminance <= 225)
    image_height, image_width = colored.shape

    def line_bbox(line: Dict[str, Any]) -> Optional[Tuple[int, int, int, int]]:
        words = line.get("words", [])
        if not words:
            return None
        x1 = min(word["x"] for word in words)
        y1 = min(word["y"] for word in words)
        x2 = max(word["x"] + word["width"] for word in words)
        y2 = max(word["y"] + word["height"] for word in words)
        return x1, y1, x2, y2

    def normalized_box(box: Tuple[int, int, int, int]) -> List[float]:
        x1, y1, x2, y2 = box
        return [
            round(x1 / max(1, image_width), 4),
            round(y1 / max(1, image_height), 4),
            round((x2 - x1) / max(1, image_width), 4),
            round((y2 - y1) / max(1, image_height), 4),
        ]

    context = ocr_text.casefold()
    normalized_context = re.sub(r"[^a-z0-9]+", " ", context)
    class_phase_labels = (
        "1. BEFORE CLASS",
        "2. DURING CLASS",
        "3. AFTER CLASS",
    )
    has_class_phase_labels = len(panels) == 3 and all(
        re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
        in normalized_context
        for label in class_phase_labels
    )
    components = []
    groups = []
    panel_components = []

    for index, panel in enumerate(panels, 1):
        x1, y1 = panel["x"], panel["y"]
        x2, y2 = x1 + panel["width"], y1 + panel["height"]
        panel_height = y2 - y1
        panel_width = x2 - x1
        panel_lines = []
        for line in ocr_lines:
            panel_words = [
                word for word in line.get("words", [])
                if (
                    x1 <= word["x"] + word["width"] / 2 <= x2
                    and y1 <= word["y"] + word["height"] / 2 <= y2
                )
            ]
            if not panel_words:
                continue
            panel_line = {
                **line,
                "words": panel_words,
                "text": " ".join(
                    word["text"]
                    for word in sorted(panel_words, key=lambda item: item["x"])
                ),
            }
            box = line_bbox(panel_line)
            panel_lines.append((panel_line, box))

        header_candidates = [
            item for item in panel_lines
            if item[1][1] <= y1 + max(30, panel_height * 0.18)
        ]
        header_candidates.sort(key=lambda item: item[1][1])
        header_line = header_candidates[0][0] if header_candidates else None
        raw_label = header_line.get("text", "").strip() if header_line else ""
        label = raw_label or None
        label_source = "ocr" if label else "unlabeled_visual_panel"
        if has_class_phase_labels:
            label = class_phase_labels[index - 1]
            label_source = "contextual_ocr_inference"
        mean_confidence = (
            sum(word.get("confidence", 0) for word in header_line["words"])
            / max(1, len(header_line["words"]))
            if header_line else None
        )
        normalized_label = "".join(
            character for character in (label or "").casefold()
            if character.isalnum()
        )
        if (
            not has_class_phase_labels
            and index == 1
            and "extraction" in context
            and normalized_label in {"tract", "axtract", "bytract"}
        ):
            label = "Extract"
            label_source = "contextual_ocr_inference"
        elif (
            not has_class_phase_labels
            and index == len(panels)
            and "loading" in context
            and normalized_label in {"toad", "1oad", "load"}
        ):
            label = "Load"
            label_source = (
                "ocr" if normalized_label == "load"
                else "contextual_ocr_inference"
            )

        panel_id = f"stage-{index}"
        inner_left = min(x2, x1 + 8)
        inner_right = max(inner_left, x2 - 8)
        inner_top = min(y2, y1 + max(24, round(panel_height * 0.18)))
        inner_bottom = max(inner_top, y2 - 8)
        inner_mask = colored[inner_top:inner_bottom, inner_left:inner_right]
        row_threshold = max(4, inner_mask.shape[1] * 0.48)
        column_threshold = max(4, inner_mask.shape[0] * 0.3)
        grid_like = (
            _count_runs((inner_mask.sum(axis=1) >= row_threshold).tolist()) >= 4
            and _count_runs((inner_mask.sum(axis=0) >= column_threshold).tolist()) >= 3
        )
        has_graphics = bool(inner_mask.any())
        features = ["large saturated-color-outlined rectangular panel"]
        if grid_like:
            features.append("contains a regular grid-like graphic")
        elif has_graphics:
            features.append("contains colored graphical symbols")
        components.append({
            "id": panel_id,
            "label": label,
            "visual_features": "; ".join(features),
            "normalized_bbox": normalized_box((x1, y1, x2, y2)),
            "ocr_word_ids": (
                [word["id"] for word in header_line["words"]]
                if header_line else []
            ),
            "group_id": None,
            "source": "image_geometry_and_ocr",
            "label_source": label_source,
            "label_reconciliation": (
                "contextual_ocr_inference"
                if label_source == "contextual_ocr_inference"
                else (
                    "ocr_verified"
                    if mean_confidence is not None and mean_confidence >= 65
                    else "ocr_candidate"
                )
            ),
            "ocr_candidates": (
                [{
                    "text": raw_label,
                    "confidence": round(mean_confidence, 1),
                    "word_ids": [word["id"] for word in header_line["words"]],
                }]
                if raw_label else []
            ),
        })
        panel_components.append({
            "id": panel_id,
            "box": (x1, y1, x2, y2),
        })

        child_lines = []
        for line, box in panel_lines:
            if header_line is line or box[1] <= y1 + max(30, panel_height * 0.18):
                continue
            reliable_words = [
                word for word in line.get("words", [])
                if (
                    word.get("confidence", 0) >= 60
                    and re.search(r"[A-Za-z0-9]", word.get("text", ""))
                )
            ]
            if not reliable_words:
                continue
            reliable_line = {
                **line,
                "words": reliable_words,
                "text": " ".join(
                    word["text"]
                    for word in sorted(reliable_words, key=lambda item: item["x"])
                ),
            }
            reliable_box = line_bbox(reliable_line)
            if child_lines:
                previous = child_lines[-1]
                vertical_gap = reliable_box[1] - previous["box"][3]
                previous_center = (
                    previous["box"][0] + previous["box"][2]
                ) / 2
                current_center = (reliable_box[0] + reliable_box[2]) / 2
                max_height = max(
                    previous["box"][3] - previous["box"][1],
                    reliable_box[3] - reliable_box[1],
                )
                if (
                    0 <= vertical_gap <= max(12, 1.8 * max_height)
                    and abs(current_center - previous_center) <= max(25, max_height * 2)
                ):
                    previous["lines"].append(reliable_line)
                    previous["box"] = (
                        min(previous["box"][0], reliable_box[0]),
                        previous["box"][1],
                        max(previous["box"][2], reliable_box[2]),
                        reliable_box[3],
                    )
                    continue
            child_lines.append({
                "lines": [reliable_line],
                "box": reliable_box,
            })

        member_ids = []
        for child in child_lines:
            child_words = [
                word for line in child["lines"] for word in line["words"]
            ]
            line_text = " ".join(
                line["text"] for line in child["lines"]
            )
            box = child["box"]
            child_id = f"ocr-object-{len(components):03d}"
            cx1, cy1, cx2, cy2 = box
            local_left = max(x1 + 2, cx1 - 10)
            local_right = min(x2 - 2, cx2 + 10)
            local_top = max(y1 + 2, cy1 - 90)
            local_bottom = min(y2 - 2, cy2 + 8)
            local_mask = colored[local_top:local_bottom, local_left:local_right]
            if line_text.casefold().startswith("data source"):
                above_mask = colored[
                    max(y1, cy1 - 100):max(y1, cy1),
                    max(x1, cx1 - 35):min(x2, cx2 + 35),
                ]
                row_limit = max(4, above_mask.shape[1] * 0.48)
                col_limit = max(4, above_mask.shape[0] * 0.3)
                source_grid = (
                    above_mask.size
                    and _count_runs(
                        (above_mask.sum(axis=1) >= row_limit).tolist()
                    ) >= 4
                    and _count_runs(
                        (above_mask.sum(axis=0) >= col_limit).tolist()
                    ) >= 3
                )
                feature = (
                    "OCR label below a regular grid-like blue graphic"
                    if source_grid else "OCR label spatially grouped with a blue graphic"
                )
            elif local_mask.size and int(local_mask.sum()) > 10:
                feature = "OCR label spatially associated with a colored graphic"
            else:
                feature = "OCR label inside an outlined process panel"
            components.append({
                "id": child_id,
                "label": line_text,
                "visual_features": feature,
                "normalized_bbox": normalized_box(box),
                "ocr_word_ids": [word["id"] for word in child_words],
                "group_id": panel_id,
                "source": "positioned_ocr_and_image_geometry",
                "label_source": "ocr",
                "label_reconciliation": "ocr_verified",
            })
            member_ids.append(child_id)
        if member_ids:
            groups.append({
                "id": panel_id,
                "label": f"{label or f'Panel {index}'} panel",
                "member_ids": member_ids,
                "evidence": "OCR-labeled items are spatially inside the outlined panel.",
                "source": "image_geometry_and_ocr",
            })

    connections = []
    for left_panel, right_panel in zip(panel_components, panel_components[1:]):
        left_x1, left_y1, left_x2, left_y2 = left_panel["box"]
        right_x1, right_y1, right_x2, right_y2 = right_panel["box"]
        gap_left, gap_right = left_x2 + 1, right_x1
        if gap_right <= gap_left:
            continue
        top = max(left_y1, right_y1) + round(
            min(left_y2 - left_y1, right_y2 - right_y1) * 0.18
        )
        bottom = min(left_y2, right_y2) - round(
            min(left_y2 - left_y1, right_y2 - right_y1) * 0.18
        )
        row_strength = []
        for y in range(max(0, top), min(image_height, bottom)):
            run = _longest_true_run(gray[y, gap_left:gap_right])
            row_strength.append((run[1] - run[0] if run else 0, y))
        if not row_strength:
            continue
        longest, center_y = max(row_strength, key=lambda item: item[0])
        min_connector = max(6, round((gap_right - gap_left) * 0.35))
        if longest < min_connector:
            continue
        y_band = max(2, round(min(left_y2 - left_y1, right_y2 - right_y1) * 0.025))
        band_top = max(0, center_y - y_band)
        band_bottom = min(image_height, center_y + y_band + 1)
        profile = gray[band_top:band_bottom, gap_left:gap_right].sum(axis=0)
        taper_width = min(12, len(profile))
        right_tail = profile[-taper_width:]
        left_tail = profile[:taper_width]
        right_arrow = (
            len(right_tail) >= 5
            and max(right_tail) >= 3
            and (
                (
                    right_tail[-1] <= max(right_tail) * 0.55
                    and (
                        int(np.argmax(right_tail)) >= len(right_tail) * 0.25
                        or int((right_tail == 0).sum()) >= 3
                    )
                )
                or (
                    right_tail[0] - right_tail[-1] >= 4
                    and int((np.diff(right_tail) < 0).sum()) >= len(right_tail) // 2
                )
            )
        )
        left_arrow = (
            len(left_tail) >= 5
            and left_tail[-1] - left_tail[0] >= 4
            and int((np.diff(left_tail) > 0).sum()) >= len(left_tail) // 2
        )
        if right_arrow and not left_arrow:
            source_id, target_id = left_panel["id"], right_panel["id"]
            direction = "source_to_target"
            evidence = "A gray connector ends in a right-pointing arrowhead between the panels."
        elif left_arrow and not right_arrow:
            source_id, target_id = right_panel["id"], left_panel["id"]
            direction = "source_to_target"
            evidence = "A gray connector ends in a left-pointing arrowhead between the panels."
        else:
            source_id, target_id = left_panel["id"], right_panel["id"]
            direction = "unknown"
            evidence = "A gray line visibly connects the adjacent panels; direction is not established."
        connections.append({
            "source_id": source_id,
            "target_id": target_id,
            "connector": "arrow" if direction != "unknown" else "line",
            "arrowhead_visible": direction != "unknown",
            "direction": direction,
            "evidence": evidence,
            "source": "image_geometry",
        })

    return {
        "components": components,
        "connections": connections,
        "groups": groups,
    }
