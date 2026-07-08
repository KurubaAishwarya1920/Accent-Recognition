@echo off
echo ====================================
echo Quick Server Start (No Training)
echo ====================================
echo.

REM Activate virtual environment
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate
) else (
    echo Virtual environment not found. Please run start_server.bat first.
    pause
    exit /b 1
)

REM Run database migrations
echo.
echo Running database migrations...
python manage.py makemigrations
python manage.py migrate

REM Start the server
echo.
echo ====================================
echo Starting Django Development Server
echo ====================================
echo.
echo Server will be available at:
echo http://localhost:8000
echo http://127.0.0.1:8000
echo.
echo Press Ctrl+C to stop the server
echo ====================================
echo.

python manage.py runserver 0.0.0.0:8000

pause
