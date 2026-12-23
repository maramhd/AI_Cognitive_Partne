# AI Cognitive Partner V2

A local, source-grounded academic AI assistant. It answers only from teacher-approved course materials and includes citations (pages, slides, sheets, OCR, image analysis, and video timestamps).

## What is in this repository

```text
app.py                 Streamlit entry point
app_helpers.py         Citation rendering helpers
demo_db_manager.py     Isolated demo data initializer
src/                   Backend: RAG, embeddings, vector DB, processing, security
ui/                    Streamlit pages and components
tests/                 Regression and workflow tests
scripts/               Setup/run helpers
docs/                  Setup and architecture notes
pyproject.toml         Project metadata and dependencies
requirements.txt       Flat dependency list
.env.example           Configuration template
```

Runtime folders (`data/`, `models/`, `bin/`, `.venv/`) are intentionally **not** part of GitHub. They stay on your machine.

## Requirements

- Python 3.11 or 3.12
- Ollama
- FFmpeg (video frames)
- Tesseract OCR (image/PDF OCR)

Models used locally:

- `qwen3:1.7b` — text generation and RAG answers
- `moondream` — optional image/video-frame understanding

**All Ollama downloads stay inside this repository** under `models/ollama`.
On Windows, `scripts\start_ollama_windows.bat` and `scripts\run_windows.bat`
set `OLLAMA_MODELS` to that folder automatically. Do not run a bare
`ollama pull` before setting the same variable, or Ollama will download to
`C:\Users\<name>\.ollama` instead.

If a model is missing, start the service first, then pull from a second
terminal with the same project path:

```bat
scripts\start_ollama_windows.bat
```

```bat
set OLLAMA_MODELS=%CD%\models\ollama
ollama pull qwen3:1.7b
ollama pull moondream
```

Embedding model: `intfloat/multilingual-e5-small`. Set `E5_MODEL_DIR` in `.env`.

## Windows

```bat
scripts\run_windows.bat
```

## Linux / Ubuntu

```bash
chmod +x scripts/*.sh
scripts/run_linux.sh
```

Open <http://localhost:8501>.

On Windows, `scripts\run_windows.bat` keeps application data, models,
Hugging Face/PyTorch/pip caches, logs, backups, and temporary files under the
project directory. Python temp files use `temp\`; model/cache files use
`models\` and `cache\`. Do not launch bare `ollama serve` or `ollama pull`;
use `scripts\start_ollama_windows.bat` so Ollama uses the project-local model
directory too. Existing files in other locations are not moved or deleted.

## Production and Demo data

Normal startup uses the existing production database in `data\local_memory.db`
(or `%ACP_DATA_DIR%\local_memory.db` when `ACP_DATA_DIR` is configured). The
Demo environment is isolated and must be selected explicitly on the sign-in
screen; it is not the default.

The Windows app stores source files under
`data\course_materials\<course-key>\<document-id>\` (or beneath the configured
`ACP_DATA_DIR`). Back up the database, FAISS index, and course-material files
together. Stop Streamlit first, then copy the complete data directory:

```powershell
$backup = "backups\data_$(Get-Date -Format yyyyMMdd_HHmmss)"
Copy-Item -Path .\data -Destination $backup -Recurse
```

To restore, stop Streamlit, preserve the current `data` directory as another
backup, then copy the contents of the chosen backup back into `data`. Do not
restore only SQLite or only FAISS: the index, metadata, and source files must
come from the same backup.

Teacher course management supports course creation/editing/archiving, ordered
units and lessons, processed material placement by lesson/concept, safe file
renaming and staged replacement, prompt revisions scoped to courses, units,
lessons, or educational tasks, and evidence-traced diagnostic reports with
review history. A replacement is processed before the previous version is
archived; every new material must finish processing before approval and
publication.

Demo credentials are available only after choosing **Demo**:

```text
demo_teacher   / TeacherDemo2026!
demo_student1  / StudentDemo2026!
demo_student2  / StudentDemo2026!
```

Initialize or reset the isolated demo environment:

```bash
python scripts/init_demo.py
python scripts/reset_demo.py
```

## Configuration

Copy `.env.example` to `.env` and adjust paths. All paths are relative to the project root by default. Do not commit `.env` or runtime data.

## Notes

- Generated answers are English-only by design; source content may be multilingual.
- Student image upload remains available as an optional tool; teacher-approved sources stay authoritative.
- Retrieval is scoped by course, enrollment, approval, and publication.
- AI preliminary assessments are advisory; the instructor owns the final grade.
- Student learning activity, pre/post scores, and learning gain are recorded locally per course.
- Studio outputs (Study Guide, Key Concepts, Flashcards, Practice Quiz, FAQs, Summary) are generated from approved sources.
- If the FAISS index was built with an incompatible embedding model, rebuild one course safely:
  ```bash
  python scripts/reindex_course.py --db-path data/local_memory.db --index-path data/faiss_index.bin --all-courses --dry-run
  python scripts/reindex_course.py --db-path data/local_memory.db --index-path data/faiss_index.bin --all-courses --backup-dir data/faiss_index_backups --yes
  ```
- See `docs/SETUP.md` for general setup and GitHub publishing.
- See `docs/UBUNTU_SETUP.md` for the detailed Arabic Ubuntu/Linux installation guide and the exact list of what to download.
