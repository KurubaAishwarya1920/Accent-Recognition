# 🚀 Accent Recognition System - Command Prompt Setup Guide

## 📋 Prerequisites
- Windows 10/11
- Python 3.8+ installed
- Command Prompt (cmd) access

## 🎯 Easy Start Options

### Option 1: Automatic Startup (Recommended)
Double-click this file: **`start_server.bat`**

### Option 2: Quick Start (If already setup)
Double-click this file: **`quick_start.bat`**

### Option 3: Manual Command Prompt Steps

---

## 🔧 Manual Setup Steps

### Step 1: Open Command Prompt
1. Press `Win + R`
2. Type `cmd` and press Enter
3. Navigate to project directory:
```cmd
cd "d:\Accent recognition _project"
```

### Step 2: Create Virtual Environment
```cmd
python -m venv venv
```

### Step 3: Activate Virtual Environment
```cmd
venv\Scripts\activate
```
You should see `(venv)` at the beginning of the line.

### Step 4: Install Dependencies
```cmd
pip install -r requirements.txt
```

### Step 5: Setup Database
```cmd
python manage.py makemigrations
python manage.py migrate
```

### Step 6: Train Model (First time only)
```cmd
python train_model.py --epochs 20 --batch-size 8
```

### Step 7: Start Server
```cmd
python manage.py runserver
```

---

## 🌐 Access the Application

Once server is running, open your web browser and go to:

- **Main Page**: http://localhost:8000
- **Accent Prediction**: http://localhost:8000/predict_accent/
- **Admin Panel**: http://localhost:8000/admin/

---

## 🛠️ Troubleshooting

### Problem: "python is not recognized"
**Solution:**
1. Make sure Python is installed
2. Add Python to PATH: 
   - Search for "Edit environment variables"
   - Click "Environment Variables"
   - Add Python installation path to PATH

### Problem: "No module named django"
**Solution:**
```cmd
pip install django djangorestframework
```

### Problem: "Model not found"
**Solution:**
```cmd
python train_model.py
```

### Problem: "Port 8000 is already in use"
**Solution:**
```cmd
python manage.py runserver 8080
```
Then access: http://localhost:8080

### Problem: Virtual environment activation fails
**Solution:**
```cmd
# Try this instead:
venv\Scripts\activate.bat
```

---

## 📱 Testing the System

### 1. Test Web Interface
1. Go to http://localhost:8000/predict_accent/
2. Register/login for an account
3. Upload an audio file (WAV, MP3, M4A)
4. View prediction results

### 2. Test API
```cmd
# Test with curl (if available)
curl -X POST http://localhost:8000/api/upload_audio/ -F "audio=@dataset/american/american_sample_01.wav"
```

---

## 🔄 Quick Commands Reference

```cmd
# Start fresh (complete setup)
cd "d:\Accent recognition _project"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python manage.py makemigrations
python manage.py migrate
python train_model.py
python manage.py runserver

# Quick restart (already setup)
cd "d:\Accent recognition _project"
venv\Scripts\activate
python manage.py runserver

# Retrain model
cd "d:\Accent recognition _project"
venv\Scripts\activate
python train_model.py --epochs 50 --batch-size 16
```

---

## 📁 Project Structure
```
Accent recognition _project/
├── start_server.bat          # Auto-setup script
├── quick_start.bat           # Quick restart script
├── requirements.txt          # Dependencies
├── manage.py                # Django management
├── train_model.py           # Model training
├── dataset/                 # Audio files
│   ├── american/
│   ├── australian/
│   ├── british/
│   └── indian/
├── ml_models/               # Trained model
│   └── accent_model.h5
└── venv/                    # Virtual environment
```

---

## 🎯 Success Indicators

✅ **Setup Complete When:**
- Virtual environment created (`venv` folder exists)
- All dependencies installed (`pip list` shows Django, TensorFlow, etc.)
- Database migrations completed
- Model trained (`ml_models/accent_model.h5` exists)
- Server starts without errors
- Web page loads at http://localhost:8000

✅ **Working System When:**
- Can register/login
- Can upload audio files
- Get prediction results with confidence scores
- See waveform and spectrogram visualizations

---

## 🆘 Need Help?

If you encounter issues:

1. **Check Python version**: `python --version` (should be 3.8+)
2. **Check dependencies**: `pip list`
3. **Check model file**: `dir ml_models\`
4. **Check database**: `dir db.sqlite3`
5. **Restart everything**: Close command prompt, delete `venv` folder, start over

---

**🎉 Your accent recognition system is ready to use!**
