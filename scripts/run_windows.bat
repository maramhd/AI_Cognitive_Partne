@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
cd /d "%ROOT%"

if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
)

set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "ACP_DATA_DIR=%ROOT%\data"
set "MODELS_DIR=%ROOT%\models"
set "CACHE_DIR=%ROOT%\cache"
set "TEMP_DIR=%ROOT%\temp"
set "LOGS_DIR=%ROOT%\logs"
set "BACKUPS_DIR=%ROOT%\backups"
set "TEMP=%ROOT%\temp"
set "TMP=%ROOT%\temp"
set "TMPDIR=%ROOT%\temp"
set "PIP_CACHE_DIR=%ROOT%\cache\pip"
set "XDG_CACHE_HOME=%ROOT%\cache"
set "HF_HOME=%ROOT%\cache\huggingface"
set "HF_HUB_CACHE=%ROOT%\cache\huggingface\hub"
set "TRANSFORMERS_CACHE=%ROOT%\cache\huggingface\hub"
set "TORCH_HOME=%ROOT%\cache\torch"
set "OLLAMA_MODELS=%ROOT%\models\ollama"
set "OLLAMA_HOST=http://localhost:11434"
set "E5_MODEL_DIR=%ROOT%\models\embeddings\multilingual-e5-small"
set "FASTEMBED_CACHE_PATH=%ROOT%\models\embeddings\fastembed"
set "EMBEDDING_MODEL=intfloat/multilingual-e5-small"
set "VECTOR_INDEX_PATH=%ROOT%\data\faiss_index.bin"
set "VECTOR_METADATA_DB=%ROOT%\data\local_memory.db"

if not exist "%ROOT%\temp" mkdir "%ROOT%\temp"
if not exist "%ROOT%\cache\pip" mkdir "%ROOT%\cache\pip"

rem Refuse to start a second copy: two instances exhaust RAM and model loading fails.
netstat -ano | findstr /r /c:":8501 .*LISTENING" >nul
if %errorlevel%==0 (
  echo.
  echo [ACP] Port 8501 is already in use - the app is already running.
  echo [ACP] Open http://localhost:8501 in your browser instead.
  echo.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -m pip install -r requirements.txt

rem Ollama runs as a background service with project-local models.
netstat -ano | findstr /r /c:":11434 .*LISTENING" >nul
if errorlevel 1 (
  start "ACP Ollama" /b cmd /c "set OLLAMA_MODELS=%ROOT%\models\ollama && set OLLAMA_HOST=http://localhost:11434 && ollama serve"
)

start "" "http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless true
endlocal
