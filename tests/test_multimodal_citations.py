"""Regression tests for multimodal citations and course-safe source handling."""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.courses.course_material_service import CourseMaterialService  # noqa: E402
from src.generation.rag import (  # noqa: E402
    RAGGenerator,
    _citation_location,
    _normalized_source_type,
)


class TestMultimodalCitations(unittest.TestCase):
    def test_extension_normalization(self):
        self.assertEqual(_normalized_source_type("png"), "image")
        self.assertEqual(_normalized_source_type(".JPG"), "image")
        self.assertEqual(_normalized_source_type("mp4"), "video")
        self.assertEqual(_normalized_source_type("video"), "video")
        self.assertEqual(_normalized_source_type("wav"), "audio")
        self.assertEqual(_normalized_source_type("pdf"), "pdf")

    def test_image_and_video_locations(self):
        image = {
            "source_type": "png",
            "image_width": 1366,
            "image_height": 768,
        }
        self.assertEqual(_citation_location(image), "OCR text (1366x768)")
        image["visual_analysis_available"] = True
        self.assertEqual(
            _citation_location(image), "Visual analysis + OCR text (1366x768)"
        )

        video = {
            "source_type": "mp4",
            "timestamp": "00:00:12 - 00:00:20",
        }
        self.assertEqual(_citation_location(video), "Time 00:00:12 - 00:00:20")
        video["timestamp"] = None
        video["metadata"] = {"timestamp_display": "00:01:05"}
        self.assertEqual(_citation_location(video), "Time 00:01:05")

    def test_context_keeps_ocr_and_timestamps(self):
        rag = RAGGenerator.__new__(RAGGenerator)
        results = [
            {
                "id": "chunk-image",
                "score": 0.9,
                "content": "[Image: ETL.png] OCR text",
                "citation": {
                    "source_file": "ETL.png",
                    "source_type": "png",
                    "page_number": None,
                    "chunk_index": 0,
                },
                "metadata": {
                    "image_width": 1366,
                    "image_height": 768,
                    "ocr_text": "Architectures and data warehouses",
                },
            },
            {
                "id": "chunk-video",
                "score": 0.8,
                "content": "[Video: lesson.mp4] [00:00:12 - 00:00:20] speech",
                "citation": {
                    "source_file": "lesson.mp4",
                    "source_type": "mp4",
                    "page_number": None,
                    "chunk_index": 1,
                },
                "metadata": {
                    "timestamp_display": "00:00:12 - 00:00:20",
                    "video_timestamp_start": 12.0,
                    "video_timestamp_end": 20.0,
                    "transcript_text": "speech",
                },
            },
        ]
        context, sources = rag._format_context_with_citations(results, 5, 4000)
        self.assertIn("[1]", context)
        self.assertIn("[2]", context)
        self.assertEqual(sources[0]["normalized_source_type"], "image")
        self.assertEqual(sources[0]["image_width"], 1366)
        self.assertTrue(sources[0]["location"].startswith("OCR text"))
        self.assertEqual(sources[1]["normalized_source_type"], "video")
        self.assertEqual(sources[1]["timestamp"], "00:00:12 - 00:00:20")
        self.assertEqual(sources[1]["timestamp_start"], 12.0)
        self.assertTrue(sources[1]["location"].startswith("Time "))

    def test_visual_evidence_uses_same_citation(self):
        rag = RAGGenerator.__new__(RAGGenerator)
        sources = [
            {
                "chunk_id": "chunk-image",
                "reference": "[1]",
                "source_type": "png",
            }
        ]
        result = {"id": "chunk-image"}
        rag._mark_visual(sources, result, "A labelled ETL diagram")
        self.assertTrue(sources[0]["visual_analysis_available"])
        self.assertEqual(sources[0]["visual_analysis"], "A labelled ETL diagram")
        self.assertEqual(sources[0]["location"], "Visual analysis + OCR text")

    def test_stored_image_report_is_reused_for_cited_answers(self):
        rag = RAGGenerator.__new__(RAGGenerator)
        result = {
            "id": "chunk-image",
            "score": 0.95,
            "citation": {"source_file": "ETL.png", "source_type": "png"},
            "metadata": {
                "academic_image_report": "## 1. النص المستخرج\nETL",
                "diagram_components": [{"id": "extract", "label": "Extract"}],
                "diagram_connections": [{
                    "source_id": "extract",
                    "target_id": "load",
                    "direction": "source_to_target",
                }],
                "uncertain_elements": [],
            },
        }
        sources = [{
            "chunk_id": "chunk-image",
            "reference": "[1]",
            "source_type": "png",
            "source_file": "ETL.png",
        }]

        note = rag._build_visual_notes(
            "ما معنى مراحل ETL؟",
            [result],
            sources,
            file_reader=lambda *_args: b"unused",
        )

        self.assertIn("STORED IMAGE ANALYSIS [1]", note)
        self.assertIn("النص المستخرج", note)
        self.assertIn("VERIFIED COMPONENTS", note)
        self.assertIn("VERIFIED RELATIONS", note)
        self.assertTrue(sources[0]["visual_analysis_available"])

    def test_academic_report_is_added_to_image_retrieval_context(self):
        rag = RAGGenerator.__new__(RAGGenerator)
        report = "## 2. تحليل عناصر المخطط\nExtract → Transform"
        result = {
            "id": "chunk-image",
            "score": 0.9,
            "content": "[Image: ETL.png] OCR text",
            "citation": {
                "source_file": "ETL.png",
                "source_type": "png",
                "chunk_index": 0,
            },
            "metadata": {
                "image_width": 1366,
                "image_height": 768,
                "ocr_text": "Extract Transform",
                "academic_image_report": report,
            },
        }

        context, sources = rag._format_context_with_citations([result], 5, 4000)

        self.assertIn("IMAGE STUDENT REPORT", context)
        self.assertIn(report, context)
        self.assertEqual(sources[0]["academic_image_report"], report)

    def test_timed_video_chunks_outrank_frame_index(self):
        results = [
            {
                "id": "frame-index",
                "score": 0.99,
                "metadata": {
                    "source_type_detail": "video_frame",
                    "frame_paths": ["frame.jpg"],
                },
            },
            {
                "id": "transcript",
                "score": 0.91,
                "metadata": {
                    "video_timestamp_start": 0.0,
                    "timestamp_display": "00:00:00 - 00:00:42",
                },
            },
        ]
        ordered = RAGGenerator._prioritize_timed_media(results)
        self.assertEqual([item["id"] for item in ordered], ["transcript", "frame-index"])


class TestCourseAndPublicationScope(unittest.TestCase):
    def test_student_materials_are_course_and_publication_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "meta.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE course_materials (doc_id TEXT, publication_status TEXT)"
            )
            conn.execute(
                "INSERT INTO course_materials VALUES (?, ?)", ("published-doc", "published")
            )
            conn.commit()
            conn.close()

            class FakeVectorStore:
                meta_db_path = db_path

                @staticmethod
                def list_documents():
                    return [
                        {
                            "doc_id": "published-doc",
                            "course_id": "course-a",
                            "filename": "allowed.pdf",
                            "status": "ready",
                            "governance_status": "approved",
                            "enabled": True,
                            "metadata": {},
                        },
                        {
                            "doc_id": "other-course-doc",
                            "course_id": "course-b",
                            "filename": "secret.pdf",
                            "status": "ready",
                            "governance_status": "approved",
                            "enabled": True,
                            "metadata": {"publication_status": "published"},
                        },
                        {
                            "doc_id": "draft-doc",
                            "course_id": "course-a",
                            "filename": "draft.pdf",
                            "status": "ready",
                            "governance_status": "approved",
                            "enabled": True,
                            "metadata": {"publication_status": "unpublished"},
                        },
                    ]

            service = CourseMaterialService.__new__(CourseMaterialService)
            service.vector_store = FakeVectorStore()
            service.list_student_courses = lambda student_id: [
                {"course_id": "course-a"},
                {"course_id": "course-b"},
            ]
            service._resolve_file_path = lambda document: Path(
                document["filename"]
            )

            allowed = service.list_student_materials("student-1", "course-a")
            self.assertEqual([item["filename"] for item in allowed], ["allowed.pdf"])

            other_course = service.list_student_materials("student-1", "course-missing")
            self.assertEqual(other_course, [])


if __name__ == "__main__":
    unittest.main()
