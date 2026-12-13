@echo off
setlocal
set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "PYTHONPYCACHEPREFIX=%PROJECT_ROOT%\.pycache"
set "DOWNLOADER_DIR=%PROJECT_ROOT%\tools-py\fireredvad_models_downloader"
set "PYTHON_SCRIPT=%DOWNLOADER_DIR%\fireredvad_download_models_gguf.py"
set "VENV_DIR=%DOWNLOADER_DIR%\.venv"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"

if not exist "%PYTHON_SCRIPT%" (
    echo ERROR: Downloader script not found: %PYTHON_SCRIPT%
    exit /b 1
)
if not exist "%PYTHON%" (
    py -3.12 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Python 3.12 is required to create the downloader environment.
        exit /b 1
    )
)
"%PYTHON%" -c "import huggingface_hub" >nul 2>&1
if errorlevel 1 (
    "%PYTHON%" -m pip install --upgrade -r "%DOWNLOADER_DIR%\requirements.txt"
    if errorlevel 1 exit /b 1
)
set "PATH=%VENV_DIR%\Scripts;%PATH%"
"%PYTHON%" "%PYTHON_SCRIPT%" %*
exit /b %errorlevel%
