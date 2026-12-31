@echo off
setlocal
chcp 65001 >nul
node "%~dp0trim_session.mjs" %*
set "RC=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RC%
