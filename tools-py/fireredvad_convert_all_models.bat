@echo off
setlocal
set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "PYTHONPYCACHEPREFIX=%PROJECT_ROOT%\.pycache"
set "CONVERTER_DIR=%PROJECT_ROOT%\tools-py\fireredvad_models_converter"
set "PYTHON_SCRIPT=%CONVERTER_DIR%\fireredvad_convert_models.py"
set "VENV_DIR=%CONVERTER_DIR%\.venv"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"

if not exist "%PYTHON_SCRIPT%" (
    echo ERROR: Converter script not found: %PYTHON_SCRIPT%
    exit /b 1
)
if not exist "%PYTHON%" (
    py -3.12 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Python 3.12 is required to create the converter environment.
        exit /b 1
    )
)
"%PYTHON%" -c "import numpy,torch" >nul 2>&1
if errorlevel 1 (
    "%PYTHON%" -m pip install --upgrade -r "%CONVERTER_DIR%\requirements.txt"
    if errorlevel 1 exit /b 1
)
set "PATH=%VENV_DIR%\Scripts;%PATH%"
pushd "%PROJECT_ROOT%"
if "%~1"=="" (
    "%PYTHON%" "%PYTHON_SCRIPT%" --all --quant all --debug
) else (
    "%PYTHON%" "%PYTHON_SCRIPT%" %*
)
set "RESULT=%errorlevel%"
popd
exit /b %RESULT%
