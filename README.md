# Accent Recognition Project Setup Guide

This guide will help you set up and run the Accent Recognition web application with CNN+LSTM model.

## 📋 Prerequisites

- Python 3.8 or higher
- Git (optional, for cloning)
- At least 4GB RAM (8GB recommended for training)
- 2GB+ free disk space

## 🚀 Step-by-Step Setup

### 1. Installation

#### Option A: Clone the Repository
```bash
git clone <repository-url>
cd "Accent recognition _project"
```

#### Option B: Use Existing Project Directory
```bash
cd "Accent recognition _project"
```

#### Create Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

#### Install Dependencies
```bash
# Install all required packages
pip install -r requirements.txt

# Verify installation
pip list
```

### 2. Database Setup

```bash
# Initialize Django database
python manage.py makemigrations
python manage.py migrate

# Create superuser (optional, for admin access)
python manage.py createsuperuser
```

### 3. Dataset Preparation

Before training, organize your audio files in the following structure:

```
dataset/
├── american/
│   ├── sample1.wav
│   ├── sample2.wav
│   └── ...
├── australian/
│   ├── sample1.wav
│   ├── sample2.wav
│   └── ...
├── british/
│   ├── sample1.wav
│   ├── sample2.wav
│   └── ...
└── indian/
    ├── sample1.wav
    ├── sample2.wav
    └── ...
```

**Audio Requirements:**
- Format: WAV, MP3, or M4A
- Sample rate: Any (will be resampled to 16kHz)
- Duration: 2-10 seconds recommended
- Minimum 10 samples per accent class (more is better)

### 4. Model Training

#### Basic Training
```bash
# Train the CNN+LSTM model
python train_model.py

# With custom parameters
python train_model.py --epochs 50 --batch-size 32 --max-frames 300
```

#### Training Options
```bash
# View all training options
python train_model.py --help

# Example with specific parameters
python train_model.py \
    --epochs 100 \
    --batch-size 16 \
    --max-frames 400 \
    --dataset dataset \
    --out ml_models/accent_model.h5
```

**Training Parameters:**
- `--epochs`: Number of training epochs (default: 40)
- `--batch-size`: Batch size for training (default: 16)
- `--max-frames`: Maximum audio frames (default: 400)
- `--dataset`: Dataset directory (default: ./dataset)
- `--out`: Output model path (default: ./ml_models/accent_model.h5)

### 5. Run the Web Server

#### Development Server
```bash
# Start Django development server
python manage.py runserver

# On specific port
python manage.py runserver 8000

# On all interfaces (for network access)
python manage.py runserver 0.0.0.0:8000
```

#### Access the Application
- Web Interface: http://localhost:8000
- Admin Panel: http://localhost:8000/admin
- API Documentation: http://localhost:8000/api/

### 6. Using the Application

#### Web Interface
1. **Register/Login**: Create an account or login
2. **Upload Audio**: Go to `/predict_accent/` to upload audio files
3. **View Results**: See accent prediction with confidence scores and visualizations

#### REST API
```bash
# Upload audio file
curl -X POST http://localhost:8000/api/upload_audio/ \
  -H "Authorization: Basic your_credentials" \
  -F "audio=@sample.wav"

# Predict accent
curl -X POST http://localhost:8000/api/predict/ \
  -H "Authorization: Basic your_credentials" \
  -H "Content-Type: application/json" \
  -d '{"file_id": "your_file_id"}'

# Get results
curl -X GET http://localhost:8000/api/results/your_file_id/ \
  -H "Authorization: Basic your_credentials"
```

## 🔧 Troubleshooting

### Common Issues

#### 1. Import Errors
```bash
# If you get import errors, try:
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

#### 2. TensorFlow Issues
```bash
# For TensorFlow CPU issues:
pip install tensorflow-cpu==2.15.0

# For GPU support (NVIDIA):
pip install tensorflow==2.15.0
```

#### 3. Audio Processing Issues
```bash
# If librosa fails to install:
pip install librosa --no-deps
pip install numpy scipy soundfile
```

#### 4. Django Migration Issues
```bash
# Reset database (WARNING: This deletes all data)
rm db.sqlite3
python manage.py makemigrations
python manage.py migrate
```

#### 5. Model Training Fails
```bash
# Check dataset structure
ls -la dataset/
ls -la dataset/american/
ls -la dataset/australian/
ls -la dataset/british/
ls -la dataset/indian/

# Ensure at least 2 samples per accent
```

### Performance Tips

#### For Better Training Performance
1. **Use GPU**: Install CUDA-compatible TensorFlow for faster training
2. **More Data**: Add more audio samples for better accuracy
3. **Balance Dataset**: Ensure equal samples per accent class
4. **Audio Quality**: Use clean, noise-free audio recordings

#### For Better Server Performance
1. **Use Production Server**: Replace development server with Gunicorn
2. **Enable Caching**: Configure Redis for session caching
3. **Use CDN**: Serve static files via CDN in production

## 📚 API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/upload_audio/` | Upload audio file |
| POST | `/api/predict/` | Predict accent |
| GET | `/api/results/{file_id}/` | Get prediction results |
| DELETE | `/api/files/{file_id}/` | Delete uploaded file |

### Response Format

```json
{
  "success": true,
  "results": {
    "accent": "american",
    "confidence": 0.85,
    "pitch": "high",
    "spectrogram_url": "/media/api_visualizations/spectrogram_123.png",
    "waveform_url": "/media/api_visualizations/waveform_123.png",
    "avg_pitch_hz": 165.4,
    "all_probabilities": {
      "american": 0.85,
      "australian": 0.05,
      "british": 0.07,
      "indian": 0.03
    }
  }
}
```

## 🎯 Next Steps

1. **Collect More Data**: Add diverse audio samples for better accuracy
2. **Fine-tune Model**: Adjust hyperparameters for better performance
3. **Add More Accents**: Extend to support additional accent types
4. **Deploy to Production**: Use proper web server and database
5. **Add Features**: Implement real-time audio recording, batch processing

## 📞 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Verify all dependencies are installed correctly
3. Ensure your dataset follows the required structure
4. Check that the model has been trained before making predictions

---

**Happy accent recognition! 🎵**
