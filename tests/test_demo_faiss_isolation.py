from pathlib import Path

import faiss

import demo_db_manager


def test_demo_initialization_creates_empty_index_in_isolated_directory(
    tmp_path,
    monkeypatch,
):
    demo_dir = tmp_path / "isolated-demo"
    demo_db = demo_dir / "local_memory_demo.db"
    demo_index = demo_dir / "faiss_index_demo.bin"
    demo_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(demo_db_manager, "DEMO_DATA_DIR", demo_dir)
    monkeypatch.setattr(demo_db_manager, "DEMO_DB_PATH", demo_db)
    monkeypatch.setattr(demo_db_manager, "DEMO_FAISS_PATH", demo_index)

    result = demo_db_manager.initialize_demo_data()

    assert result["status"] == "success"
    assert demo_db.is_file()
    assert demo_index.is_file()
    index = faiss.read_index(str(demo_index))
    assert index.ntotal == 0
