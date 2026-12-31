@echo off
setlocal
chcp 65001 >nul
title DSH session trim (last 20 turns)

echo This will compact the huge DSH session:
echo   session-6945b043-c522-4988-b9b2-d78ff8c93ce6
echo from ~164 MB to roughly 10 MB, keeping the most recent 20 turns.
echo.
echo The original log is backed up under %%USERPROFILE%%\.dsh\session-backups first.
echo.
echo IMPORTANT: fully quit DeepSeek Harness before continuing.
echo            The script refuses to run while DeepSeek Harness.exe is active.
echo.
set /p CONFIRM=Type Y and press Enter to continue (anything else cancels): 
if /i not "%CONFIRM%"=="Y" (
  echo Cancelled.
  pause
  exit /b 0
)

node "%~dp0trim_session.mjs" --session session-6945b043-c522-4988-b9b2-d78ff8c93ce6 --turns 20 --apply
echo.
echo Exit code: %ERRORLEVEL%
echo If this succeeded, restart DeepSeek Harness to load the trimmed session.
pause
