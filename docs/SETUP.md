# Setup Guide

For the detailed Arabic Ubuntu/Linux installation guide, see [`UBUNTU_SETUP.md`](UBUNTU_SETUP.md).

## 1. Local Windows (existing machine)

1. Keep `.venv/`, `data/`, `models/`, and `bin/` on this machine.
2. Copy `.env.example` to `.env` if you do not already have one.
3. Run:

```bat
scripts\run_windows.bat
```

4. Open <http://localhost:8501>.

If Ollama is not running, use `scripts\start_ollama_windows.bat`.

## 2. Fresh Ubuntu laptop

```bash
sudo apt update
sudo apt install -y git curl python3 python3-venv python3-pip \
  ffmpeg tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus tesseract-ocr-ara

curl -fsSL https://ollama.com/install.sh | sh
ollama serve
```

In another terminal:

```bash
ollama pull qwen3:1.7b
ollama pull moondream

git clone https://github.com/maramhd/AI_Cognitive_Partne.git
cd AI_Cognitive_Partne

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
```

Download the embedding model:

```bash
pip install huggingface_hub
huggingface-cli download intfloat/multilingual-e5-small \
  --local-dir "$PWD/models/embeddings/multilingual-e5-small"
```

Run:

```bash
chmod +x scripts/*.sh
scripts/run_linux.sh
```

Open <http://localhost:8501>.

## 3. Publishing to GitHub

Only source files are tracked. Runtime data, models, virtual environments, databases, and FAISS indexes are ignored by `.gitignore`.

```bash
git status
git add .gitignore .env.example README.md pyproject.toml requirements.txt
git add app.py app_helpers.py demo_db_manager.py
git add src ui tests scripts docs
git commit -m "Portable multimodal RAG workspace"
git remote add origin https://github.com/maramhd/AI_Cognitive_Partne.git
git branch -M main
git push -u origin main
```

Never force-add ignored binaries.

## 4. Important compatibility rule

A FAISS index must be queried with the same embedding model used to build it. If you clone on a new machine without the old index, start fresh and re-upload sources. Do not copy an old `faiss_index.bin` unless you also provide the matching E5 model via `E5_MODEL_DIR`.
