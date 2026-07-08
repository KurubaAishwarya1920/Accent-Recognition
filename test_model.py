"""
Test script to verify model functionality without Django setup.
"""

import os
import sys
import numpy as np
import tensorflow as tf
import librosa
import pickle
from pathlib import Path

# Set Django settings manually to avoid configuration issues
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'accent_recognition.settings')

def load_model():
    """Load the trained accent model and label encoder."""
    model_path = Path("ml_models/accent_model.h5")
    encoder_path = model_path.with_suffix('.pkl')
    
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Please train the model first.")
    
    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    print(f"Loading label encoder from: {encoder_path}")
    with open(encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    
    return model, label_encoder

def extract_mfcc(audio_path, max_frames=400):
    """Extract MFCC features from audio file."""
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=160)
    
    # Pad or truncate to max_frames
    if mfcc.shape[1] > max_frames:
        mfcc = mfcc[:, :max_frames]
    else:
        pad_width = max_frames - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
    
    # Transpose to (frames, mfcc) for model input
    return mfcc.T

def detect_pitch(audio_path):
    """Detect if pitch is high or low using fundamental frequency."""
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    # Extract fundamental frequency using librosa's piptrack
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr, threshold=0.1)
    
    # Get the dominant pitch for each frame
    pitch_values = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]
        if pitch > 0:  # Only consider non-zero pitches
            pitch_values.append(pitch)
    
    if not pitch_values:
        return "unknown", 0.0
    
    # Calculate average pitch
    avg_pitch = np.mean(pitch_values)
    
    # Determine if high or low based on median pitch range
    threshold = 140  # Hz
    pitch_category = "high" if avg_pitch > threshold else "low"
    
    return pitch_category, avg_pitch

def normalize_features(mfcc_features):
    """Normalize MFCC features."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    # Fit on dummy data - in production, you'd save the scaler during training
    dummy_data = np.random.randn(1000, mfcc_features.shape[1])
    scaler.fit(dummy_data)
    
    # Normalize
    normalized = scaler.transform(mfcc_features)
    return normalized

def test_model():
    """Test the trained model with sample audio files."""
    print("=" * 50)
    print("Testing Accent Recognition Model")
    print("=" * 50)
    
    try:
        # Load model
        model, label_encoder = load_model()
        print(f"✓ Model loaded successfully")
        print(f"✓ Classes: {list(label_encoder.classes_)}")
        
        # Test with sample files
        accents = ['american', 'australian', 'british', 'indian']
        
        for accent in accents:
            sample_file = Path(f'dataset/{accent}/{accent}_sample_01.wav')
            
            if not sample_file.exists():
                print(f"⚠ Sample file not found: {sample_file}")
                continue
            
            print(f"\n--- Testing {accent.upper()} accent ---")
            print(f"File: {sample_file}")
            
            # Extract features
            mfcc_features = extract_mfcc(sample_file)
            mfcc_features = normalize_features(mfcc_features)
            mfcc_features = np.expand_dims(mfcc_features, axis=0)
            
            print(f"MFCC shape: {mfcc_features.shape}")
            
            # Make prediction
            predictions = model.predict(mfcc_features)[0]
            predicted_class_idx = np.argmax(predictions)
            predicted_accent = label_encoder.classes_[predicted_class_idx]
            confidence = float(predictions[predicted_class_idx])
            
            # Detect pitch
            pitch_category, avg_pitch = detect_pitch(sample_file)
            
            print(f"Predicted accent: {predicted_accent}")
            print(f"Confidence: {confidence:.3f}")
            print(f"Pitch: {pitch_category} ({avg_pitch:.1f} Hz)")
            print(f"All probabilities: {dict(zip(label_encoder.classes_, [round(p, 3) for p in predictions]))}")
            
            # Check if prediction matches actual accent
            is_correct = predicted_accent == accent
            status = "✓" if is_correct else "✗"
            print(f"Correct prediction: {status}")
        
        print("\n" + "=" * 50)
        print("Model testing completed!")
        print("=" * 50)
        
    except Exception as e:
        print(f"✗ Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model()
