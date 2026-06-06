@echo off
rem Launch transcription GUI (uses pythonw to hide the console window)
set "VENV=%~dp0.venv\Scripts"
if exist "%VENV%\pythonw.exe" (
    start "" "%VENV%\pythonw.exe" "%~dp0transcribe_gui.py"
) else (
    start "" "%VENV%\python.exe" "%~dp0transcribe_gui.py"
)
