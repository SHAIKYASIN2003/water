@echo off
echo =======================================================
echo Starting Water Quality AI Agent Web Server...
echo =======================================================
cd /d "%~dp0"
start "" "http://127.0.0.1:8000"
python server.py
pause
