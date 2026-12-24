@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Run-GpuBenchmark.ps1"
if errorlevel 1 (
  echo.
  echo The benchmark stopped because of an error. Check the message above.
  pause
)
endlocal
