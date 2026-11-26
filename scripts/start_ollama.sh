#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$ROOT/models/ollama}"

exec ollama serve
