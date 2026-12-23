# Technical Audit for Scientific Article

**Project:** AI Cognitive Partner V2  
**Audit scope:** Actual source code, configuration, installed runtime, and tests in the workspace  
**Audit date:** 2026-12-20

## 1. Project Overview

AI Cognitive Partner V2 is a local-first, Streamlit-based educational assistant. The implemented system combines course-scoped document ingestion, OCR/media processing, SQLite metadata, FAISS vector retrieval, and local Ollama or Transformers text generation. The application entry point is [app.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/app.py), and the UI is organized under [ui/](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui).

The project is modular rather than monolithic. It separates presentation, backend services, document processing, embeddings, vector storage, LLM access, memory, security, course management, assignments, assessment, and analytics into packages under [src/](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src).

## 2. Verified System Architecture

### Presentation Layer

- Streamlit frontend and page routing: [app.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/app.py), [ui/layout.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/layout.py), [ui/navigation.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/navigation.py)
- Main pages include teacher dashboard, course management, lesson generation, student workspace, diagnostics, submissions, and administration under [ui/pages/](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/pages).
- Streamlit session state is used for authentication, selected course, source selection, conversation state, and UI state. The initial state and page dispatch are in [app.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/app.py), with chat state in [ui/pages/ai_workspace.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/pages/ai_workspace.py).

### Application / Backend Layer

- Central pipeline initialization occurs in `initialize_pipeline()` in [app.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/app.py).
- Backend responsibilities are implemented as service classes and modules, including `CourseMaterialService`, `ConversationService`, `AssignmentService`, `DiagnosticService`, `LessonGenerator`, `AuthenticationService`, and `ActivityService`.
- Database connection management uses SQLite with foreign keys, WAL journaling, and a 30-second timeout in `connect()` in [src/core/database.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/core/database.py).

### AI and RAG Layer

- Query embedding and retrieval: `RAGGenerator.retrieve_grounding()` in [src/generation/rag.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/rag.py).
- Embedding generation: `EmbeddingGenerator` in [src/embeddings/embedding_generator.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/embeddings/embedding_generator.py).
- FAISS search and metadata access: `FAISSVectorStore.search()` in [src/vector_database/faiss_vector_db.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/vector_database/faiss_vector_db.py).
- Local LLM integration: `LocalLLM`, `OllamaBackend`, and `TransformersBackend` in [src/llm/local_llm.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/llm/local_llm.py).

### Document and Media Processing

- Format routing: `UnifiedDocumentProcessor.process_document()` in [src/document_processing/unified_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/unified_processor.py).
- PDF, text, and Markdown processing: [src/document_processing/doc_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/doc_processor.py).
- DOCX, PPTX, XLSX, CSV, notebook, image, video, and audio processors are separate modules under [src/document_processing/](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing), [src/image_processing/](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/image_processing), [src/video_processing/](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/video_processing), and [src/audio_processing/](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/audio_processing).

### Data Storage

- Primary SQLite database: `data/local_memory.db`, configurable through `ACP_DATA_DIR`; FAISS index: `data/faiss_index.bin`. Evidence: [src/core/config.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/core/config.py), [app.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/app.py).
- Demo isolation is supported through the demo database and FAISS paths, as implemented in [demo_db_manager.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/demo_db_manager.py) and [src/core/database.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/core/database.py).

### Main Data Flow

1. A student or teacher submits a query or uploads a file through Streamlit.
2. Uploads are validated and persisted by `CourseMaterialService.import_document()`.
3. `UnifiedDocumentProcessor` routes the file to a format processor.
4. Extracted text and media-derived text are divided into `DocumentChunk` objects.
5. `EmbeddingGenerator` creates 384-dimensional vectors.
6. `FAISSVectorStore.insert_embeddings()` stores vectors in FAISS and chunk/document metadata in SQLite.
7. Retrieval embeds the query, searches FAISS with course/approval/publication filters, deduplicates results, and formats a numbered context.
8. `RAGGenerator` combines the fixed system prompt, optional teacher guidance, retrieved context, and user query.
9. `LocalLLM` sends the request to Ollama or, if selected by fallback logic, a local cached Transformers model.
10. Citations are validated, the response is displayed, and conversation/activity messages are persisted.

## 3. Technology Stack and Versions

| Technology | Manifest Version / Installed Version | Purpose | Evidence |
|---|---|---|---|
| Python | `>=3.11,<3.13`; runtime observed 3.13.12 | Application runtime | [pyproject.toml](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/pyproject.toml); runtime probe |
| Streamlit | `>=1.28.0`; installed 1.66.1 | Web UI and session state | [requirements.txt](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/requirements.txt); [app.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/app.py) |
| SQLite | Python standard-library SQLite; no separate package version | Primary relational metadata and memory | [src/core/database.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/core/database.py) |
| FAISS CPU | `>=1.7.4`; installed 1.15.1 | Vector similarity index | [requirements.txt](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/requirements.txt); `FAISSVectorStore` |
| FastEmbed | `>=0.7.3`; installed 0.9.1 | ONNX embedding fallback | [src/embeddings/embedding_generator.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/embeddings/embedding_generator.py) |
| NumPy | `>=1.24.0`; installed 2.4.6 | Vector processing | [requirements.txt](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/requirements.txt) |
| PyMuPDF | `>=1.26.4`; installed 2.0 | PDF text and image extraction | [src/document_processing/doc_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/doc_processor.py) |
| python-docx | `>=1.1.0`; installed 1.2.0 | DOCX extraction | [src/document_processing/docx_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/docx_processor.py) |
| python-pptx | `>=1.0.0`; installed 1.0.2 | PPTX extraction | [src/document_processing/pptx_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/pptx_processor.py) |
| OpenPyXL | `>=3.1.0`; installed 3.1.5 | XLSX extraction | [src/document_processing/xlsx_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/xlsx_processor.py) |
| Pillow | `>=10.0.0`; installed 12.2.0 | Image processing | [requirements.txt](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/requirements.txt) |
| faster-whisper | `>=1.0.0`; installed 1.2.1 | Audio/video transcription | [src/video_processing/video_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/video_processing/video_processor.py) |
| Ollama | 0.40.23 observed; no pinned application package version | Local LLM service | [src/llm/local_llm.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/llm/local_llm.py); runtime probe |
| PyTesseract | `>=0.3.10`; installed status not verifiable by import/package metadata | OCR interface | [requirements.txt](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/requirements.txt); [src/image_processing/ocr_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/image_processing/ocr_processor.py) |
| Transformers / Torch | manifest minimums; package metadata not present in the observed Python 3.13 environment | Optional cached local LLM and E5 embedding backend | [requirements.txt](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/requirements.txt); [src/llm/local_llm.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/llm/local_llm.py) |
| pytest | `>=7.0.0`; installed 9.2.0 | Test runner | [pyproject.toml](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/pyproject.toml) |

Dependency management uses both [requirements.txt](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/requirements.txt) and [pyproject.toml](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/pyproject.toml). The project version is `0.1.0` in `pyproject.toml`; application configuration reports version `2.0.0` through `app_version()` in [src/core/config.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/core/config.py).

## 4. RAG Implementation Details

### Upload and supported formats

- Teacher/course uploads use `st.file_uploader` and `CourseMaterialService.import_document()` in [ui/pages/course_management.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/pages/course_management.py) and [src/courses/course_material_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/courses/course_material_service.py).
- Supported document types: PDF, TXT, Markdown, DOCX, PPTX, XLSX, CSV, IPYNB.
- Supported image types: PNG, JPG/JPEG, WEBP, TIFF, BMP.
- Supported video types: MP4, M4V, MOV, AVI, MKV, MPEG/MPG.
- Supported audio types: MP3, WAV, M4A, OGG, AAC, WEBM, FLAC, OPUS, WMA.
- Evidence: `UnifiedDocumentProcessor.get_supported_formats()` in [src/document_processing/unified_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/unified_processor.py).

### Extraction and cleaning

- PDF text uses PyMuPDF; page extraction and OCR fallback are implemented in `DocumentProcessor._process_pdf()` in [src/document_processing/doc_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/doc_processor.py).
- DOCX paragraphs/tables use `python-docx`; PPTX slide text uses `python-pptx`; XLSX and CSV use sheet/row extraction.
- Jupyter notebooks extract Markdown and code cells.
- Image OCR uses Tesseract and optional RapidOCR/multistage processing in [src/image_processing/ocr_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/image_processing/ocr_processor.py).
- Video processing uses FFmpeg for audio extraction/frame sampling and faster-whisper for transcription in [src/video_processing/video_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/video_processing/video_processor.py).
- Audio processing uses faster-whisper and FFmpeg; metadata-only chunks are retained if transcription is unavailable. Evidence: [src/audio_processing/audio_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/audio_processing/audio_processor.py).
- Embedded images are extracted from PDF/DOCX/PPTX and registered for OCR/visual analysis by [src/document_processing/image_extractor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/image_extractor.py).
- Text normalization removes extra whitespace and applies format-specific trimming. The chunking code is in [src/document_processing/doc_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/doc_processor.py) and format-specific processors.

### Chunking

- Unified default: chunk size `1000` characters and overlap `200` characters.
- DOCX/PPTX/XLSX/CSV processors use the same 1000/200 defaults unless constructed with another value.
- Notebook processor uses chunk size `500` and is not overlap-configured in the notebook class.
- PDF/text boundary-aware chunking uses the configured size and overlap in `DocumentProcessor._create_chunks()`.
- Evidence: [src/document_processing/unified_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/unified_processor.py), [src/document_processing/doc_processor.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/document_processing/doc_processor.py).

### Embeddings

- Primary model: `intfloat/multilingual-e5-small`.
- Dimension: `384`.
- E5 passage/query prefixes: `passage: ` for document text and `query: ` for queries.
- Generation uses mean pooling of the final hidden state and L2 normalization.
- Implemented fallbacks:
  - FastEmbed multilingual MiniLM: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  - Optional FastEmbed/BGE models for explicitly configured model names
  - Deterministic 384-dimensional hash fallback when no real model is available
- Evidence: [src/embeddings/embedding_generator.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/embeddings/embedding_generator.py), [src/core/config.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/core/config.py).

### Vector database and retrieval

- Vector database: FAISS CPU.
- Index type: `IndexFlatIP` wrapped in `IndexIDMap2`, operating as cosine similarity after L2 normalization.
- SQLite stores chunks, document metadata, course, source status, publication state, embedding model, and row IDs.
- Query retrieval default: top-k `10`. The RAG chat path has `top_k=10`; lesson generation defaults to `12`.
- Retrieved results are deduplicated by content and timed media is prioritized over untimed frame-index chunks.
- Final context is limited to `5` chunks and `2000` characters in normal RAG generation.
- Grounding threshold: `0.76` cosine score for semantic relevance.
- No learned cross-encoder or separate reranking model is implemented. Deduplication and timed-media prioritization are the only post-retrieval ranking adjustments.
- Search applies course, enabled source, governance, and publication filters before top-k truncation.
- Evidence: [src/vector_database/faiss_vector_db.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/vector_database/faiss_vector_db.py), [src/generation/rag.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/rag.py).

### Context and citations

- Retrieved excerpts are formatted with `[1]`, `[2]`, and so on.
- Citations include source filename, source type, PDF page, PPTX slide, XLSX sheet/cell, DOCX heading/paragraph, image analysis/OCR, or media timestamp.
- `_format_context_with_citations()` and `_citation_location()` implement citation construction in [src/generation/rag.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/rag.py).
- `validate_citation_references()` flags response citation numbers outside the source list.

### Knowledge-base updates

- Reindexing and staged FAISS generations are implemented. Candidate indexes are written to generation-specific paths, verified, and activated atomically through SQLite `vector_index_state`.
- Document replacement and deletion update SQLite and publish staged index generations.
- There are explicit scripts for reindexing and stuck-media recovery: [scripts/reindex_course.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/scripts/reindex_course.py) and [scripts/reprocess_stuck_media.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/scripts/reprocess_stuck_media.py).

## 5. LLM and Prompt Engineering

### Model and runtime

- Exact configured text model tag: `qwen3:1.7b`.
- Ollama host: `http://localhost:11434` by default.
- Ollama timeout: `120` seconds.
- RAG generation limit: `256` output tokens in `RAGGenerator`; broader configuration default is `2048` tokens.
- Temperature: `0.1` for RAG and diagnostic generation.
- Concurrent request limit: `1` configured.
- The runtime `api/tags` probe confirmed `qwen3:1.7b` installed with GGUF Q4_K_M quantization and 2.0B parameter metadata.
- Ollama integration uses `/api/generate` and `/api/tags` in [src/llm/local_llm.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/llm/local_llm.py).
- `think=False` is sent for Ollama generation.
- A local cached Transformers backend exists as fallback but does not download model weights.

### Vision model

- Optional vision model: `moondream`, or other recognized Ollama vision families.
- The runtime probe confirmed `moondream:latest` installed with Q4_0 quantization.
- Vision capability is verified only for optional image/video analysis, not for the text RAG path. Evidence: [src/llm/local_llm.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/llm/local_llm.py).

### Prompt structure

The RAG prompt is assembled as:

```text
System:
Fixed source-grounding and citation rules
+ optional guided-learning rules
+ optional most-specific active teacher prompt

User:
"Based on the following context, answer the question."
+ numbered retrieved excerpts
+ visual analysis/OCR notes, if available
+ the original student question
+ deterministic answer-language hint, when applicable
```

Evidence: `RAGGenerator.SYSTEM_PROMPT`, `_create_rag_prompt()`, `_response_language_hint()`, and `generate_response()` in [src/generation/rag.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/rag.py).

The teacher prompt is configurable through `course_ai_prompts` and scoped to course, unit, lesson, or task. The fixed grounding/citation rules remain non-overridable in `append_teacher_guidance()` in [src/courses/course_ai_prompt_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/courses/course_ai_prompt_service.py).

Separate prompts exist for:

- General RAG chat: [src/generation/rag.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/rag.py)
- Guided learning: [src/generation/guided_learning.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/guided_learning.py)
- AI lecture generation: [src/generation/lesson_generator.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/lesson_generator.py)
- Diagnostic report narrative: [src/assessment/diagnostic_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/assessment/diagnostic_service.py)

Conversation history is persisted, but the RAG call itself is passed only the current query and retrieved context; no prior user/assistant turns are combined into `_create_rag_prompt()`. Evidence: [ui/pages/ai_workspace.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/pages/ai_workspace.py) and [src/generation/rag.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/rag.py).

There is no explicit general prompt tokenizer/context-window truncation implementation for RAG. The source context is manually bounded to `2000` characters and `5` chunks, and generation is bounded to `256` tokens.

## 6. Student Functionalities

| Function | Classification | Evidence |
|---|---|---|
| Authentication and registration | Implemented and verified in code/tests | `AuthenticationService`, `authenticate_user()`, `create_user()` in [src/users/authentication_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/users/authentication_service.py) and [src/security/user_manager.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/security/user_manager.py) |
| Educational material access | Implemented and verified in code/tests | Course enrollment and published-source filtering in [src/vector_database/faiss_vector_db.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/vector_database/faiss_vector_db.py) |
| Browsing/searching | Implemented | Course/workspace source lists and source selection in [ui/pages/ai_workspace.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/pages/ai_workspace.py) |
| Natural-language questions | Implemented | Chat input and `RAGGenerator.generate_response()` in [ui/pages/ai_workspace.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/pages/ai_workspace.py) |
| AI-generated answers | Implemented, runtime availability depends on model | `RAGGenerator` and `LocalLLM` |
| Source references | Implemented | Citation construction and validation in [src/generation/rag.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/rag.py) |
| Explanations and guided learning | Implemented | `GUIDED_LEARNING_PROMPT` and student metadata/participation logic in [src/generation/guided_learning.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/guided_learning.py) |
| Alternative explanations | Partial | Guided learning and studio tools exist, but no dedicated alternative-explanation workflow is clearly isolated |
| Critical analysis | Partial | The fixed prompt can distinguish evidence and explanation, but no dedicated critical-analysis rubric or verification workflow is identified |

## 7. Teacher Functionalities

| Function | Classification | Evidence |
|---|---|---|
| Upload documents/images/videos | Implemented | `CourseMaterialService.import_document()`, [ui/pages/course_management.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/pages/course_management.py) |
| Classification | Implemented | Material catalog metadata and `MaterialCatalogService` in [src/courses/material_catalog.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/courses/material_catalog.py) |
| Review and approval | Implemented | `approve()`, `reject()`, publication workflow in [src/courses/course_material_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/courses/course_material_service.py) |
| Publishing | Implemented | `publish()` and publication-status filtering in [src/courses/course_material_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/courses/course_material_service.py) |
| AI instruction configuration | Implemented | Versioned `course_ai_prompts` in [src/courses/course_ai_prompt_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/courses/course_ai_prompt_service.py) |
| Student activity monitoring | Implemented | `student_learning_activity` and `ActivityService` in [src/analytics/activity_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/analytics/activity_service.py) |
| Statistics and reports | Implemented in code | Analytics and diagnostics pages/services, although empirical scientific validity is unverified |
| Knowledge-base updates | Implemented | Reindex, staged generations, replacement, and deletion in [src/vector_database/faiss_vector_db.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/vector_database/faiss_vector_db.py) |

## 8. Diagnostic Assessment

- Diagnostic question generation is implemented via quiz/study tools and assignment-related workflows, but no standalone fully configurable diagnostic question generator is clearly evidenced. Classification: partial.
- Student answer/evidence processing is implemented through submissions, test evidence, quizzes, recordings, and concept matching.
- Rules use concept names and keywords, minimum scored evidence counts, mastery/developing/needs-support bands, and confidence rules. Evidence: `_build_baseline()` and `generate_report()` in [src/assessment/diagnostic_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/assessment/diagnostic_service.py).
- Learning gaps are identified as `needs_support`, `developing`, or `insufficient_evidence`.
- Feedback/recommendations are generated through deterministic localized templates and optional LLM narrative refinement.
- Reports are persisted by `save_report()` and can have immutable snapshots and review history.
- Teacher access to diagnostic reports is evidenced through teacher/student diagnostic UI and report review services.
- AI preliminary assignment assessment exists; instructor final grading remains separate. Evidence: [src/assignments/ai_feedback_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/assignments/ai_feedback_service.py) and [src/assignments/assignment_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/assignments/assignment_service.py).

## 9. AI Lecture Generation

- Source selection: implemented through course-scoped retrieval of approved and published materials.
- Lecture draft generation: implemented by `LessonGenerator.generate()`.
- Content structuring: generated in bounded stages with fixed lesson sections.
- Editing: teacher UI and lesson editing controls are present.
- Review/approval/publishing: there is no clearly evidenced dedicated lesson review/approval/publishing status workflow; material publication is implemented, but lecture publication is not verified. Classification: partial.
- Evidence: [src/generation/lesson_generator.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/generation/lesson_generator.py), [ui/pages/lesson_generator.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/ui/pages/lesson_generator.py).

## 10. Multilingual Capabilities

- Russian and English diagnostic labels and report templates are implemented in [src/assessment/diagnostic_service.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/assessment/diagnostic_service.py).
- RAG prompts instruct the model to answer in the student's query language; Russian and Arabic are named explicitly, while other languages fall back to English in the prompt text.
- `_response_language_hint()` deterministically adds `Answer in Russian` or `Answer in Arabic`; English has no explicit hint.
- No general language detector is implemented; matching is prompt-driven and final hint-driven.
- The embedding model is named `intfloat/multilingual-e5-small`, but retrieval correctness for Russian/English is not demonstrated by real-model numerical tests.
- Explicit translation is not found. Language matching is delegated to the LLM.
- README text claiming English-only answers is contradicted by the current source code and language-matching tests; the actual implementation is prompt-driven multilingual matching.

## 11. Database Structure

The central vector-store SQLite schema is implemented in `_init_sqlite()` in [src/vector_database/faiss_vector_db.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/vector_database/faiss_vector_db.py). Main tables include:

- `users`
- `course_enrollments`
- `courses`
- `documents`
- `chunks`
- `document_hashes`
- `source_status`
- `images`
- `knowledge_items`
- `course_materials`
- `vector_index_state`
- `assignments`
- `assignment_concept_links`
- `assignment_attachments`
- `student_submissions`
- `submission_files`
- `assessment_rubrics`
- `ai_preliminary_assessments`
- `instructor_final_grades`
- `conversations`
- `conversation_messages`
- `student_learning_activity`
- `course_concepts`
- `course_units`
- `course_lessons`
- `course_ai_prompts`
- `student_diagnostic_reports`
- `material_versions`

Some of these are created by the FAISS store, memory backend, feature services, or startup `_ensure_core_tables()`. A production-schema inventory is needed because documentation and code indicate production/demo differences.

SQLite stores chunk content and metadata, course/document relationships, and row IDs. FAISS stores the 384-dimensional normalized vectors. The `chunks.row_id` is the mapping from SQLite chunk records to FAISS internal vector IDs. FAISS `IndexIDMap2` maps those IDs to chunk IDs.

Backup mechanisms include timestamped data-directory backups documented in [README.md](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/README.md), recovery folders under [backups/](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/backups), staged FAISS generations, and migration backup support in [src/core/migration.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/core/migration.py). The migration system is not applied automatically.

## 12. Testing Evidence and Results

Targeted audit run: `91 passed in 22.35s` for RAG quality, language matching, diagnostics, lesson generation, media processing, and embedding compatibility test files.

| Test area | Procedure | Available evidence | Observed result | Missing evidence |
|---|---|---|---|---|
| Functional testing | Unit and service tests across authentication, courses, materials, assignments, conversations | Many `tests/test_*.py` files | Targeted suite passed; no project-wide baseline was executed | Full-suite test run and run log |
| RAG quality harness | In-memory fake embeddings/vector store/LLM; golden facts and citation assertions | [tests/evaluation/test_rag_quality.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/tests/evaluation/test_rag_quality.py) | 91 targeted tests passed, including harness coverage | Real embedding retrieval and real Ollama answer relevance metrics |
| Answer relevance | Golden grounded facts and retrieval scoping checks | RAG quality harness | Implementation-level pass | Human-rated relevance, recall, precision, and nDCG |
| Source-reference verification | Citation [n] validity against source count | RAG quality harness | Invalid-reference detection passed in test | Real source-grounded verification across document types |
| Russian/English testing | Prompt and deterministic hint assertions | [tests/test_language_matching_prompt.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/tests/test_language_matching_prompt.py) | Prompt-language tests passed | Real Russian/English retrieval and answer-quality evaluation |
| Prompt compliance | Prompt string and call-structure assertions | RAG/language tests | Passed | Human or rubric-based compliance testing on real model |
| Long-prompt behavior | Lesson stage limits and bounded context constants | Lesson generator tests | Bounded implementation present | Long-context stress test and measured behavior |
| Diagnostic testing | Deterministic report rules and LLM fallback | [tests/test_diagnostic_prototype.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/tests/test_diagnostic_prototype.py) | Targeted tests passed | Learner-study validity, inter-rater reliability, predictive validity |
| Lecture generation | Lesson structure and retrieval tests | [tests/test_lesson_generator.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/tests/test_lesson_generator.py) | Targeted tests passed | Human quality review, factual accuracy, usability |
| Performance/response time | `RAGResult.latency_seconds` exists and Ollama measures latency | Some unit objects set latency | No real latency dataset found | Mean/p95 TTFT or end-to-end latency under hardware |
| Concurrent/multi-user | SQLite WAL and configured concurrent LLM limit `1` | Configuration and database code | No stress evidence | Concurrent user, lock, and throughput measurements |
| OCR benchmark | Tesseract comparison against a reference image | [tests/test_image_analysis_benchmark.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/tests/test_image_analysis_benchmark.py) | Benchmark procedure exists | Numerical benchmark result not supplied by a full benchmark run |

## 13. Hardware and Runtime Environment

Confirmed hardware:

- Windows 10, 64-bit
- Intel Core i7-7500U, 2.70 GHz
- 8 GB RAM (7.89 GB usable)
- AMD Radeon R5 M430, 2 GB
- Intel HD Graphics 620
- 112 GB Kingston SSD
- Text model: Qwen3 1.7B
- Runtime: Ollama

Verified runtime:

- Python: 3.13.12 observed, while the project declares Python `>=3.11,<3.13`.
- Ollama: 0.40.23
- Active text model: `qwen3:1.7b`
- Quantization: Q4_K_M
- Vision model: `moondream:latest`, Q4_0
- Whisper device default: CPU; `WHISPER_COMPUTE_TYPE=int8`.
- LLM device setting: default `cpu` in [src/core/config.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/src/core/config.py).
- GPU acceleration is not evidenced for Ollama or embedding generation. The presence of GPUs and Ollama support does not establish that these workloads use GPU.
- CPU inference is the only explicit device configuration. Ollama runtime placement is not verifiable from project code alone.

## 14. Technical Limitations

Code-based findings:

- RAG generation is bounded manually, and prior conversation turns are not supplied to the model prompt.
- There is no reranker or cross-encoder.
- The deterministic hash embedding fallback can preserve functionality but does not provide semantic embeddings.
- Embedding compatibility is guarded by model-name checks.
- Context is limited to `2000` characters and `5` chunks; documents can be fragmented despite legal retrieval.
- Ollama generation retries HTTP 500/503 briefly, but concurrent Ollama requests are configured to `1`.
- SQLite operations are synchronous in a Streamlit process; no task queue or dedicated background worker is implemented.
- Session state is browser/runtime state, while conversations and memory persist in SQLite.
- Student access checks and source/course filters are implemented, but publication and governance consistency depend on the database state.
- SQLite WAL is enabled for connections created through `connect()`, but other direct SQLite connections may not use the centralized settings.
- A Zep cloud-memory compatibility path exists, but normal local operation defaults to SQLite.
- PDF/image OCR quality depends on available binaries/models and extraction quality.
- Video/audio transcription may create metadata-only chunks if Whisper or FFmpeg is unavailable.
- The project declares Python `<3.13`, but the observed runtime is 3.13.12; key optional ML packages were not visible in that environment's package metadata.

Hardware/theoretical concerns:

- Qwen3 1.7B generation on CPU with 8 GB RAM may be slow and memory-sensitive.
- E5, Whisper, Ollama, OCR, and video frame processing can compete for memory.
- FAISS searches scale with vector count and become slower for broad unfiltered searches.
- Multiple simultaneous Streamlit users would share local model/process resources.
- Disk use can grow through staged FAISS generations, media files, OCR artifacts, backups, and cache data.

## 15. Future Development Recommendations

1. Conduct real-model RAG evaluation with Russian and English documents and human relevance/citation judgments.
2. Add a benchmark manifest with fixed datasets, retrieval metrics, citation accuracy, and latency measurements.
3. Add a reranker or hybrid retrieval only after benchmarking the current FAISS baseline.
4. Explicitly preserve prior conversation context in RAG using a bounded history policy.
5. Add prompt/context token accounting and truncation, not only character/chunk limits.
6. Add dedicated end-to-end lecture review, editing history, approval, and publication states.
7. Consolidate package/dependency metadata and verify the supported Python runtime.
8. Document and test GPU/CPU placement for Ollama, Whisper, OCR, and embedding generation.
9. Add concurrent-user load tests and resource monitoring.
10. Produce a production schema migration inventory and automated schema validation.

## 16. Missing Information That Requires Researcher Confirmation

1. Confirm the exact Python environment used in the study, because the runtime observed is 3.13.12 while `pyproject.toml` supports only 3.11/3.12.
2. Confirm whether Ollama actually used GPU acceleration during the reported use, since project code does not record or evidence it.
3. Confirm the exact Qwen3 1.7B quantization and Ollama model digest from a controlled run.
4. Confirm whether the primary E5 model, FastEmbed fallback, or hash fallback produced the vectors in the deployed knowledge base.
5. Confirm the production database and FAISS index generation currently in use.
6. Confirm whether real participants, user studies, or publication studies have been conducted.
7. Confirm whether the teacher, student, and lecture workflows have received manual pedagogical review.

# A. Facts Safe to Report in a Scientific Article

- The application is implemented with Python and Streamlit.
- Its backend is organized into modular document, course, embedding, vector, LLM, assessment, and security modules.
- The entry point is [app.py](/H:/AI%20Cognitive%20Partner/ai-engineering-hub-main/ai-cognitive-partner-v2/app.py).
- SQLite is the primary metadata and application database.
- FAISS CPU with `IndexFlatIP`/`IndexIDMap2` is used as the vector store.
- The primary embedding model is `intfloat/multilingual-e5-small` with 384 dimensions.
- Passage/query embeddings use E5 prefixes and L2 normalization.
- The default RAG top-k is `10`; the final context is limited to `5` chunks and `2000` characters.
- No reranker is implemented.
- The configured text model is `qwen3:1.7b` and Ollama is the preferred local backend.
- Ollama is configured for `http://localhost:11434`, 120-second timeout, 256 RAG output tokens, and temperature `0.1`.
- Ollama 0.40.23 was observed locally, with Qwen3 1.7B and Moondream tags available.
- Supported formats include PDF, TXT, Markdown, DOCX, PPTX, XLSX, CSV, IPYNB, common image formats, and common audio/video formats.
- Video processing uses FFmpeg and faster-whisper; image OCR uses Tesseract/optional RapidOCR.
- Course materials require approval and publication before normal retrieval.
- Teacher prompts can be scoped to course, unit, lesson, or task.
- Russian and English diagnostic/report handling is implemented.
- RAG language matching is prompt-driven rather than explicitly translated or detected.
- Conversation messages and learning activity can be stored in SQLite.
- Targeted tests yielded `91 passed in 22.35s`.
- The project provides staged FAISS generation and recovery scripts.

# B. Tests and Measurements Still Required

- Real-model retrieval relevance and recall/precision/nDCG on a representative entrepreneurship corpus.
- Russian and English answer-quality evaluation by human experts.
- Source citation correctness against original pages/slides/timestamps.
- Hallucination and abstention rate on out-of-corpus questions.
- Prompt-instruction compliance under normal and adversarial prompts.
- Long prompt/context overflow and truncation behavior.
- Diagnostic validity, classification agreement, and learner outcome evaluation.
- Lecture factuality, pedagogical quality, usability, and teacher review workflow.
- OCR accuracy on the actual educational corpus.
- Video and audio transcription word error rate.
- Response latency, TTFT, throughput, and memory use on the confirmed hardware.
- Concurrent multi-user load testing.
- Ollama CPU-versus-GPU placement and utilization measurement.
- Embedding fallback-performance comparison, especially hash fallback versus real embeddings.
- Full test-suite execution and reproducible test report.
- Production/schema backup/restore verification across SQLite, FAISS, and source files.
