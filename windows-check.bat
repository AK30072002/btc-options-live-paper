@echo off
rem Tries every live price feed for half a minute. It starts no test and places no order.
cd /d "%~dp0"
set PYTHONUTF8=1
where py >nul 2>nul
if errorlevel 1 goto nopython
if not exist .venv\Scripts\btc.exe (
  echo Setting up, this takes a minute or two ...
  py -3 -m venv .venv
  .venv\Scripts\python -m pip install -q .
)
if not exist .venv\Scripts\btc.exe goto failed
.venv\Scripts\btc --settings config\india.toml check
pause
exit /b 0
:nopython
echo Python is missing. Install it from python.org, then open this file again.
pause
exit /b 1
:failed
echo The setup did not work. Take a picture of this window and send it to Claude.
pause
exit /b 1
