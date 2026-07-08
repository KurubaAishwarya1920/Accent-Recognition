@echo off
echo ====================================
echo Accent Recognition System Startup
echo ====================================
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo Virtual environment created.
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Check if model exists
if not exist "ml_models\accent_model.h5" (
    echo.
    echo Model not found! Training new model...
    echo This may take a few minutes...
    python train_model.py --epochs 20 --batch-size 8
    echo.
    echo Model training completed!
)

REM Run database migrations
echo.
echo Running database migrations...
python manage.py makemigrations
python manage.py migrate

REM Create superuser (optional)
echo.
echo Creating admin user (optional - press Ctrl+C to skip)...
python manage.py createsuperuser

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
