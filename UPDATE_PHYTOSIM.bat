@echo off
setlocal
cd /d "%~dp0"
call STOP_PHYTOSIM.bat
if errorlevel 1 exit /b 1
call BACKUP_PHYTOSIM.bat
if errorlevel 1 exit /b 1
call SETUP_PHYTOSIM.bat
if errorlevel 1 exit /b 1
call START_PHYTOSIM.bat
