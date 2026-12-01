@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "OLLAMA_MODELS=%ROOT%\models\ollama"
if not exist "%OLLAMA_MODELS%\blobs" mkdir "%OLLAMA_MODELS%\blobs"
if not exist "%OLLAMA_MODELS%\manifests" mkdir "%OLLAMA_MODELS%\manifests"
cd /d "%ROOT%"
ollama serve
endlocal
