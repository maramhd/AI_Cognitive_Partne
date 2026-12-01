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

If Ollama is not running, use `scripts\start_ollama_windows.bat`. It sets
`OLLAMA_MODELS` to `models\ollama` inside this project, so no model is ever
downloaded to the `C:` user profile. If you pull a model manually, set the
same variable in that terminal first:

```bat
set OLLAMA_MODELS=%CD%\models\ollama
ollama pull qwen3:1.7b
```

## 2. Fresh Ubuntu laptop

```bash
sudo apt update
sudo apt install -y git curl python3 python3-venv python3-pip \
  ffmpeg tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus tesseract-ocr-ara

curl -fsSL https://ollama.com/install.sh | sh

# Replace this with the absolute path of your cloned project.
export OLLAMA_MODELS="/absolute/path/to/AI_Cognitive_Partne/models/ollama"
ollama serve
```

In another terminal, use the **same** `OLLAMA_MODELS` value:

```bash
export OLLAMA_MODELS="/absolute/path/to/AI_Cognitive_Partne/models/ollama"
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

## 3. Video transcription and timestamped citations

Video audio is transcribed in five-minute segments to limit memory use. The
default CPU configuration uses the multilingual `tiny` Whisper model with two
CPU threads. If memory is still limited, set these values in `.env`, then use
**Retry video transcription** on a previously imported video that contains
metadata only:

```text
WHISPER_MODEL_SIZE=tiny
WHISPER_CPU_THREADS=1
```

After processing, review the extracted transcript in Course Management before
approving and publishing the video. Answers based on a transcript include the
video time range in their source citation. The bundled or installed FFmpeg
package must include both `ffmpeg` and `ffprobe`.

## 4. Publishing to GitHub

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

## 5. Important compatibility rule

A FAISS index must be queried with the same embedding model used to build it. If you clone on a new machine without the old index, start fresh and re-upload sources. Do not copy an old `faiss_index.bin` unless you also provide the matching E5 model via `E5_MODEL_DIR`.
