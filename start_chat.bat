@echo off
cd /d "%~dp0"
title Weather chat - close this window to stop
echo Starting the weather chat. Close this window to stop it.
uv run app.py %*
pause
