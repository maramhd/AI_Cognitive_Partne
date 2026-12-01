@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
cd /d "%ROOT%"

if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
)

set "ACP_DATA_DIR=%ROOT%\data"
set "MODELS_DIR=%ROOT%\models"
set "OLLAMA_MODELS=%ROOT%\models\ollama"
set "OLLAMA_HOST=http://localhost:11434"
set "E5_MODEL_DIR=%ROOT%\models\embeddings\multilingual-e5-small"

".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
endlocal
