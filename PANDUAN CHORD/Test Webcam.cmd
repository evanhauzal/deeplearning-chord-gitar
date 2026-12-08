@echo off
cd /d "%~dp0"
python -B scripts\benchmark_overlay\auto_chord_overlay.py --source 0 --chord C
if errorlevel 1 pause
