@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\launch\play_danger5.ps1" %*
if errorlevel 1 (
    echo The run could not be verified. Check the message above.
    pause
    exit /b 1
)
endlocal
