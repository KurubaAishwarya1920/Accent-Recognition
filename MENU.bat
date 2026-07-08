@echo off
title Accent Recognition System
color 0A
echo.
echo  ================================================
echo     ACCENT RECOGNITION SYSTEM - MAIN MENU
echo  ================================================
echo.
echo  1. Start Server (Quick)
echo  2. Full Setup (First Time)
echo  3. Train Model Only
echo  4. Test Model
echo  5. View Project Status
echo  6. Exit
echo.
echo  ================================================
set /p choice="Enter your choice (1-6): "

if "%choice%"=="1" goto quick_start
if "%choice%"=="2" goto full_setup
if "%choice%"=="3" goto train_model
if "%choice%"=="4" goto test_model
if "%choice%"=="5" goto check_status
if "%choice%"=="6" goto exit

echo Invalid choice! Please try again.
pause
goto menu

:quick_start
echo.
echo Starting server...
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate
    python manage.py runserver
) else (
    echo Virtual environment not found! Please run option 2 first.
    pause
)
goto menu

:full_setup
echo.
echo Starting full setup...
echo.

REM Create virtual environment
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Database setup
echo Setting up database...
python manage.py makemigrations
python manage.py migrate

REM Train model
echo Training model...
python train_model.py --epochs 20 --batch-size 8

echo.
echo Setup completed! Starting server...
python manage.py runserver
goto menu

:train_model
echo.
echo Training model...
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate
    python train_model.py --epochs 30 --batch-size 8
) else (
    echo Virtual environment not found! Please run option 2 first.
    pause
)
goto menu

:test_model
echo.
echo Testing model...
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate
    python simple_test.py
) else (
    echo Virtual environment not found! Please run option 2 first.
    pause
)
goto menu

:check_status
echo.
echo Checking project status...
echo.

REM Check Python
python --version
echo.

REM Check virtual environment
if exist "venv" (
    echo [✓] Virtual environment exists
) else (
    echo [✗] Virtual environment missing
)

REM Check dependencies
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate
    echo.
    echo Checking key dependencies:
    python -c "import django; print(f'Django: {django.__version__}')" 2>nul || echo [✗] Django not installed
    python -c "import tensorflow; print(f'TensorFlow: {tensorflow.__version__}')" 2>nul || echo [✗] TensorFlow not installed
    python -c "import librosa; print(f'Librosa: {librosa.__version__}')" 2>nul || echo [✗] Librosa not installed
    python -c "import numpy; print(f'NumPy: {numpy.__version__}')" 2>nul || echo [✗] NumPy not installed
)

REM Check model
if exist "ml_models\accent_model.h5" (
    echo [✓] Model file exists
) else (
    echo [✗] Model file missing
)

REM Check dataset
if exist "dataset\american\american_sample_01.wav" (
    echo [✓] Dataset exists
) else (
    echo [✗] Dataset missing or incomplete
)

REM Check database
if exist "db.sqlite3" (
    echo [✓] Database exists
) else (
    echo [✗] Database missing
)

echo.
pause
goto menu

:exit
echo.
echo Thank you for using Accent Recognition System!
echo.
exit

:menu
cls
goto start
