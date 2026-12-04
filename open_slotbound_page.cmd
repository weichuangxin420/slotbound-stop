@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
uv run --script "%~dp0slotbound_web.py" %*
set "slotbound_page_exit=%errorlevel%"
if not "%slotbound_page_exit%"=="0" pause
exit /b %slotbound_page_exit%
