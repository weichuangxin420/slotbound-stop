@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
uv run --script "%~dp0slotbound_stop.py" %*
set "slotbound_exit=%errorlevel%"
echo.
pause
exit /b %slotbound_exit%
