"""
V2 automated tests.
"""

import sys, os, tempfile, hashlib, shutil
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
os.environ.setdefault("HF_HOME", str(_PROJECT_ROOT / "cache" / "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"
os.environ.setdefault(
    "E5_MODEL_DIR",
    str(_PROJECT_ROOT / "models" / "embeddings" / "multilingual-e5-small"),
)


def test_imports():
    from src.llm.local_llm import LocalLLM
    from src.embeddings.embedding_generator import EmbeddingGenerator
    from src.vector_database.faiss_vector_db import FAISSVectorStore
    from src.document_processing.unified_processor import UnifiedDocumentProcessor
    from src.document_processing.doc_processor import DocumentProcessor
    from src.memory.memory_layer import NotebookMemoryLayer
    from src.memory.sqlite_memory import SQLiteMemoryBackend
    from src.generation.rag import RAGGenerator, RAGResult
    from src.security.security import validate_upload, sanitize_filename
    from src.image_processing.ocr_processor import OCRProcessor
    from src.video_processing.video_processor import VideoProcessor
    print("[PASS] All imports")


def test_unified_processor():
    up = UnifiedDocumentProcessor() if False else None
    from src.document_processing.unified_processor import UnifiedDocumentProcessor
    up = UnifiedDocumentProcessor()
    formats = up.get_supported_formats()
    assert ".pdf" in formats
    assert ".docx" in formats
    assert ".pptx" in formats
    assert ".xlsx" in formats
    assert ".mp4" in formats
    print(f"[PASS] Unified processor: {len(formats)} formats")


def test_docx_processor():
    from docx import Document
    from src.document_processing.docx_processor import DOCXProcessor
    path = os.path.join(tempfile.gettempdir(), "t.docx")
    doc = Document()
    doc.add_paragraph("Hello world")
    doc.save(path)
    proc = DOCXProcessor()
    chunks = proc.process_document(path)
    assert len(chunks) >= 1
    os.remove(path)
    print(f"[PASS] DOCX: {len(chunks)} chunks")


def test_pptx_processor():
    from pptx import Presentation
    from src.document_processing.pptx_processor import PPTXProcessor
    path = os.path.join(tempfile.gettempdir(), "t.pptx")
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Title"
    slide.placeholders[1].text = "Content"
    prs.save(path)
    proc = PPTXProcessor()
    chunks = proc.process_document(path)
    assert len(chunks) >= 1
    assert chunks[0].metadata.get("slide_number") == 1
    os.remove(path)
    print(f"[PASS] PPTX: {len(chunks)} chunks")


def test_xlsx_processor():
    import openpyxl
    from src.document_processing.xlsx_processor import XLSXProcessor
    path = os.path.join(tempfile.gettempdir(), "t.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["A", "B"])
    ws.append([1, 2])
    wb.save(path)
    proc = XLSXProcessor()
    chunks = proc.process_document(path)
    assert len(chunks) >= 1
    os.remove(path)
    print(f"[PASS] XLSX: {len(chunks)} chunks")


def test_security():
    from src.security.security import validate_upload, sanitize_filename
    ok, _ = validate_upload("test.pdf", 1024)
    assert ok
    ok, _ = validate_upload("test.exe", 1024)
    assert not ok
    try:
        sanitize_filename("../hack.pdf")
        assert False
    except ValueError:
        pass
    print("[PASS] Security")


def test_memory():
    from src.memory.sqlite_memory import SQLiteMemoryBackend
    db_path = os.path.join(tempfile.mkdtemp(), "mem.db")
    db = SQLiteMemoryBackend(db_path=db_path)
    db.store_session_id("s1")
    assert db._get_stored_session_id() == "s1"
    db.save_conversation_turn(user_query="Q", assistant_response="", user_id="u", session_id="s1")
    hist = db.get_conversation_history(user_id="u", session_id="s1")
    assert len(hist) == 1
    assert hist[0]["role"] == "user"
    db.save_conversation_turn(user_query="Q2", assistant_response="A2", user_id="u", session_id="s1")
    hist = db.get_conversation_history(user_id="u", session_id="s1")
    assert any(h["role"] == "assistant" and h["content"] == "A2" for h in hist)
    print("[PASS] Memory")


def test_faiss():
    from src.vector_database.faiss_vector_db import FAISSVectorStore
    tmpdir = tempfile.mkdtemp()
    store = FAISSVectorStore(
        index_path=os.path.join(tmpdir, "t.index"),
        meta_db_path=os.path.join(tmpdir, "t.db"),
        embedding_dim=384,
    )
    assert store.consistency_check()["consistent"]
    store._db.close()
    shutil.rmtree(tmpdir, ignore_errors=True)
    print("[PASS] FAISS")


def test_rag_result():
    from src.generation.rag import RAGResult
    r = RAGResult(query="q", response="answer [1]", sources_used=[{"source_file": "f.pdf", "page_number": 1}], retrieval_count=1)
    assert r.success
    print("[PASS] RAG result")


if __name__ == "__main__":
    tests = [test_imports, test_unified_processor, test_docx_processor, test_pptx_processor,
             test_xlsx_processor, test_security, test_memory, test_faiss, test_rag_result]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {t.__name__}: {e}")
            failed += 1
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'='*50}")