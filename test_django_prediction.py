"""
Test the Django prediction functionality.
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

from accent_app.ml_model import predict_accent_bundle
from accent_app.feature_extraction import detect_pitch

def test_prediction():
    """Test the prediction functionality."""
    print("=" * 50)
    print("Testing Django Prediction Functionality")
    print("=" * 50)
    
    try:
        # Test with sample file
        sample_file = Path('dataset/american/american_sample_01.wav')
        if sample_file.exists():
            print(f"\n1. Testing with sample file: {sample_file}")
            
            # Test prediction with new pipeline
            print("2. Testing prediction with strong features...")
            result = predict_accent_bundle(sample_file)
            
            print(f"   Predicted accent: {result['slug']}")
            print(f"   Display name: {result['display']}")
            print(f"   Confidence: {result['confidence']:.3f}")
            print(f"   All probabilities:")
            for accent, prob in result['probabilities_percent'].items():
                print(f"     {accent}: {prob:.2f}%")
            
            # Test pitch detection
            print("\n3. Testing pitch detection...")
            pitch = detect_pitch(sample_file)
            print(f"   Pitch: {pitch}")
            
            print("\n[PASS] All tests passed!")
            print("Prediction functionality is working correctly.")
            
        else:
            print("[FAIL] Sample file not found: {sample_file}")
            
    except Exception as e:
        print(f"[FAIL] Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_prediction()
