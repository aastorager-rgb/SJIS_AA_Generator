@echo off
setlocal
set "AA_APP=%~dp0SJIS_AA_Generator_0.2.8.py"
for %%D in (".venv" "venv") do (
  if exist "%~dp0%%~D\Scripts\pythonw.exe" (
    start "" "%~dp0%%~D\Scripts\pythonw.exe" "%AA_APP%"
    exit /b
  )
)
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\pythonw.exe" (
  start "" "%VIRTUAL_ENV%\Scripts\pythonw.exe" "%AA_APP%"
  exit /b
)
pyw -3 "%AA_APP%"
