#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export ACP_DATA_DIR="${ACP_DATA_DIR:-$ROOT/data}"
export MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$ROOT/models/ollama}"
export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
export E5_MODEL_DIR="${E5_MODEL_DIR:-$ROOT/models/embeddings/multilingual-e5-small}"

if [ ! -f .venv/bin/activate ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

exec python -m streamlit run app.py --server.port 8501
