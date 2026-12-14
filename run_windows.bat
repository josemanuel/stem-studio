@echo off
setlocal
cd /d "%~dp0"

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo [!] No se encuentra ffmpeg en el PATH.
  echo     Instala con:  winget install Gyan.FFmpeg
  echo     y vuelve a abrir esta ventana.
  pause
  exit /b 1
)

if not exist venv\Scripts\python.exe (
  echo Creando entorno virtual con Python 3.12...
  py -3.12 -m venv venv
  if errorlevel 1 (
    echo [!] Hace falta Python 3.12:  winget install Python.Python.3.12
    pause
    exit /b 1
  )
  call venv\Scripts\activate.bat
  python -m pip install -U pip
  rem Usa requirements-gpu.txt si tienes una NVIDIA:
  pip install -r requirements.txt
  if errorlevel 1 (
    echo [!] Falló la instalación de dependencias.
    pause
    exit /b 1
  )
) else (
  call venv\Scripts\activate.bat
)

python stem_studio.py
if errorlevel 1 pause
