@echo off
setlocal
cd /d "%~dp0"

rem ------------------------------------------------------------
rem  Pick the first Python interpreter that can import PyQt6.
rem  (Kept ASCII-only on purpose: cmd.exe mis-parses UTF-8 .bat)
rem ------------------------------------------------------------
set "PYEXE="
set "PYLAUNCH="
set "CAND=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"

if not exist "%CAND%" goto try_py12
"%CAND%" -c "import PyQt6.QtWidgets" >nul 2>&1
if errorlevel 1 goto try_py12
set "PYEXE=%CAND%"
goto run

:try_py12
py -3.12 -c "import PyQt6.QtWidgets" >nul 2>&1
if errorlevel 1 goto try_py3
set "PYLAUNCH=py -3.12"
goto run

:try_py3
py -3 -c "import PyQt6.QtWidgets" >nul 2>&1
if errorlevel 1 goto try_python
set "PYLAUNCH=py -3"
goto run

:try_python
python -c "import PyQt6.QtWidgets" >nul 2>&1
if errorlevel 1 goto no_python
set "PYLAUNCH=python"
goto run

:no_python
echo.
echo [ERROR] No Python interpreter with PyQt6 was found.
echo Install the dependencies first:
echo     pip install -r py_reviewer\requirements.txt
echo.
pause
exit /b 1

:run
echo Using interpreter: %PYEXE%%PYLAUNCH%
if defined PYEXE (
    "%PYEXE%" -m py_reviewer %*
) else (
    %PYLAUNCH% -m py_reviewer %*
)
if errorlevel 1 (
    echo.
    echo [ERROR] Startup failed. Please send the message above to the developer.
    pause
)
endlocal
