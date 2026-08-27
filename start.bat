@echo off
setlocal
cd /d "%~dp0"
title === WeMM-Embedding Launcher === DO NOT CLOSE THIS WINDOW ===

echo.
echo ################################################################
echo #                                                              #
echo #   WeMM-Embedding Image Search - Launcher                     #
echo #                                                              #
echo #   *** DO NOT CLOSE THIS WINDOW ***                           #
echo #   First run will download 5-6 GB and takes 5-15 minutes.    #
echo #   Wait for "[5/5] Launching Streamlit" message.             #
echo #                                                              #
echo ################################################################
echo.

echo [1/5] Checking Python
python --version >nul 2>&1
if errorlevel 1 goto :err_python
python --version
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 goto :err_pyver
goto :step2

:err_python
color 0C
echo.
echo [ERROR] Python is not installed or not on PATH.
echo Install Python 3.10+ from https://www.python.org/downloads/
echo During install, CHECK "Add Python to PATH".
echo.
pause
exit /b 1

:err_pyver
color 0C
echo.
echo [ERROR] Python 3.10+ is required.
echo.
pause
exit /b 1

:step2
echo.

echo [2/5] Setting up virtual environment
if exist ".venv\Scripts\activate.bat" goto :venv_ready
if exist ".venv" goto :venv_incomplete
goto :venv_create

:venv_incomplete
echo   Found incomplete .venv, removing it
rmdir /s /q .venv
if errorlevel 1 goto :err_rmdir

:venv_create
echo   Creating .venv - this may take a minute
python -m venv .venv
if errorlevel 1 goto :err_vcreate
call .venv\Scripts\activate.bat
echo   .venv created.
echo   Upgrading pip - using Tsinghua mirror
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
goto :venv_done

:err_rmdir
color 0C
echo.
echo [ERROR] Cannot remove incomplete .venv - files may be locked by antivirus.
echo Try one of these fixes:
echo   1. Add D:\AI\WeMM_Embedding_search to your antivirus whitelist
echo   2. Wait for antivirus scan to finish, then run this script again
echo   3. Manually delete the .venv folder in File Explorer, then retry
echo.
pause
exit /b 1

:err_vcreate
color 0C
echo.
echo [ERROR] Failed to create virtual environment.
echo This usually means antivirus is locking files in .venv.
echo Add D:\AI\WeMM_Embedding_search to your antivirus whitelist, then retry.
echo.
pause
exit /b 1

:venv_ready
call .venv\Scripts\activate.bat
python -c "import sys; print('   Using existing .venv - Python', sys.version.split()[0])" 2>nul
if errorlevel 1 goto :err_pyexec
goto :venv_done

:err_pyexec
color 0C
echo.
echo [ERROR] .venv\Scripts\python.exe cannot be executed.
echo This is almost always caused by antivirus locking the file.
echo Try one of these fixes:
echo   1. Add D:\AI\WeMM_Embedding_search to your antivirus whitelist
echo   2. Wait a minute for antivirus scan to finish, then run this script again
echo   3. Delete the .venv folder manually, then run this script again
echo.
pause
exit /b 1

:venv_done
echo.

echo [3/5] Checking GPU PyTorch
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'" >nul 2>&1
if errorlevel 1 goto :install_torch
echo   GPU torch ready.
goto :step4

:install_torch
color 0E
echo.
echo [INFO] Installing GPU PyTorch - CUDA 12.1 - from pytorch.org
echo   Downloading about 2.5 GB; please be patient.
echo   You will see a progress bar during the download.
echo.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 goto :err_torch
echo   GPU torch installed.
goto :step4

:err_torch
color 0C
echo.
echo [ERROR] Failed to install GPU torch.
echo If pytorch.org is unreachable, edit this file to use a mirror:
echo   --index-url https://mirrors.aliyun.com/pytorch-wheels/cu121
echo.
pause
exit /b 1

:step4
echo.

echo [4/5] Checking other dependencies
python -c "import streamlit, sentence_transformers, numpy, pandas, PIL, huggingface_hub, accelerate, pillow_heif" >nul 2>&1
if errorlevel 1 goto :install_deps
echo   All dependencies ready.
goto :step5

:install_deps
color 0E
echo.
echo [INFO] Installing remaining dependencies - Tsinghua mirror
echo   Downloading about 3 GB; please be patient.
echo   You will see a progress bar during the download.
echo.
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 goto :err_deps
echo   Dependencies installed.
goto :step5

:err_deps
color 0C
echo.
echo [ERROR] pip install failed.
echo Try: pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
echo.
pause
exit /b 1

:step5
echo.

python -c "import torch; print('   GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE - CPU mode is very slow')"
echo.

if "%HF_ENDPOINT%"=="" (
    echo Tip: To speed up model downloads, set a mirror:
    echo      setx HF_ENDPOINT https://hf-mirror.com
    echo.
)

echo [5/5] Launching Streamlit on http://localhost:8501
echo   If your browser does NOT open automatically,
echo   manually navigate to: http://localhost:8501
echo   Press Ctrl+C in THIS window to stop the server.
echo.

set STREAMLIT_GATHER_USAGE_STATS=false
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

where streamlit >nul 2>&1
if errorlevel 1 (
    streamlit run app.py --server.headless=true --browser.gatherUsageStats=false
) else (
    streamlit run app.py --server.headless=true --browser.gatherUsageStats=false
)

set RC=%errorlevel%
if %RC% neq 0 (
    color 0C
    echo.
    echo [ERROR] Streamlit exited with code %RC%.
)
echo.
echo ################################################################
echo #  Streamlit has stopped. Press any key to close this window.  #
echo ################################################################
pause
endlocal
