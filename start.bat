@echo off
rem Double-click launcher for Windows.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start.ps1
rem Keep the window open on a failure so the message can be read.
if errorlevel 1 pause
