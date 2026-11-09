@echo off
setlocal EnableDelayedExpansion
REM ============================================================
REM  Chat UI launcher (small models, local machine)
REM  Starts the chat page from THIS repo no matter which drive it lives on.
REM  Weights are looked up OUTSIDE the repo, see ARCHIVE_ROOTS in
REM  ops\chat\webchat.py:
REM      C:\my_projects\checkpoints\{m500l,n336,S16_arms}
REM      D:\checkpoints\{250M,336-XL}
REM ============================================================
for %%i in ("%~dp0..\..") do set "REPO=%%~fi"
set "PORT=8765"
title Chat UI - starting...

REM ---- 1. stop any old server holding the port -----------------
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":%PORT%" ^| findstr LISTENING') do (
  echo [kill] old server pid=%%p
  taskkill /f /pid %%p >nul 2>&1
)
timeout /t 2 >nul

REM ---- 2. start from the repo (module form keeps imports sane) --
cd /d "%REPO%"
set "PYTHONPATH=%REPO%"
set "PYTHONIOENCODING=utf-8"
echo [start] %REPO%
start "" pythonw -m ops.chat.webchat >> _webchat_run.log 2>> _webchat_run.log.err

REM ---- 3. wait for the port ------------------------------------
set /a N=0
:wait
timeout /t 1 >nul
set /a N+=1
netstat -ano | findstr ":%PORT%" | findstr LISTENING >nul && goto ready
if %N% lss 90 goto wait
echo.
echo [FAIL] server did not listen on %PORT% within 90s.
echo ------- last lines of _webchat_run.log.err -------
powershell -NoProfile -Command "Get-Content '%REPO%\_webchat_run.log.err' -Tail 15"
echo ---------------------------------------------------
pause
exit /b 1

:ready
echo [ok] listening on %PORT%  (took %N%s)
start "" "http://127.0.0.1:%PORT%/chat"
timeout /t 2 >nul
exit /b 0
