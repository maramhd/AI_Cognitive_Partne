@echo off
setlocal
set "ROOT=%~dp0.."
set "OLLAMA_MODELS=%ROOT%\models\ollama"
ollama serve
endlocal
