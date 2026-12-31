@echo off
setlocal
title NEW_1 upstream llama.cpp CPU fallback

set "MODEL=%~1"
if "%MODEL%"=="" (
    set /p "MODEL=Enter the full path to your GGUF model: "
)
if not defined MODEL (
    echo No model path was provided.
    pause
    exit /b 2
)
if not exist "%MODEL%" (
    echo Model file was not found: "%MODEL%"
    pause
    exit /b 2
)

echo Starting the explicit upstream llama.cpp CPU fallback.
echo This is separate from NEW_1 native CPU engine development.
echo Health endpoint: http://127.0.0.1:8000/health
echo Press Ctrl+C to stop the server.

"%~dp0inference_server.exe" --llama-server "%~dp0llama-server.exe" --model "%MODEL%" --gpu-layers 0 --threads 4 --max-context 4096 --port 8000
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo Upstream CPU fallback exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
