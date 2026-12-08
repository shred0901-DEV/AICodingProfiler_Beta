@echo off
chcp 65001 >nul
title AI Coding Profiler - Sync Tool
cd /d "%~dp0"

set PYTHON_CMD=
where python >nul 2>nul
if %ERRORLEVEL% equ 0 (
    set PYTHON_CMD=python
) else (
    where py >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        set PYTHON_CMD=py
    )
)

if "%PYTHON_CMD%"=="" (
    echo [ERROR] Python is not found.
    pause
    exit /b 1
)

echo Running log scan and sync...
%PYTHON_CMD% run.py --sync-only
pause
