@echo off
setlocal
rem User-level opt-out only. No simulation, network request or elevation.
"%SystemRoot%\System32\setx.exe" POWERSHELL_TELEMETRY_OPTOUT 1
if errorlevel 1 (
  echo Could not save the user-level telemetry opt-out.
  echo No simulation has been started. Keep the blocked run paused.
  pause
  exit /b 1
)
echo.
echo Saved POWERSHELL_TELEMETRY_OPTOUT=1 for future processes.
echo Fully close and reopen Codex / the ChatGPT work environment.
echo Existing processes do not inherit this change automatically.
echo No simulation has been started by this script.
pause
exit /b 0
