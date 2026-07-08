"""
Quick test to verify Django prediction works without unicode issues.
"""

import os
import sys
import django
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

# Set up Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'accent_recognition.settings')
django.setup()

from accent_app.views import _load_model, _extract_mfcc, _detect_pitch

def quick_test():
    """Quick test of prediction functionality."""
    print("Testing Django Prediction Functionality")
    print("-" * 40)
    
    try:
        # Test model loading
        model, label_encoder = _load_model()
        print("SUCCESS: Model loaded")
        print(f"Classes: {list(label_encoder.classes_)}")
        
        # Test with sample file
        sample_file = Path('dataset/american/american_sample_01.wav')
        if sample_file.exists():
            mfcc = _extract_mfcc(sample_file)
            pitch_category, avg_pitch = _detect_pitch(sample_file)
            
            # Test prediction
            mfcc_features = mfcc.reshape(1, mfcc.shape[0], mfcc.shape[1])
            predictions = model.predict(mfcc_features)[0]
            predicted_class_idx = predictions.argmax()
            predicted_accent = str(label_encoder.classes_[predicted_class_idx])
            confidence = float(predictions[predicted_class_idx])
            
            print(f"Prediction: {predicted_accent}")
            print(f"Confidence: {confidence:.3f}")
            print(f"Pitch: {pitch_category} ({avg_pitch:.1f} Hz)")
            
            print("SUCCESS: All prediction functions working!")
            print("Web interface should now work correctly.")
            
        else:
            print("ERROR: Sample file not found")
            
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    quick_test()
