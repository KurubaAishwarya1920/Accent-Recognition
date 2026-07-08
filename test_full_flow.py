"""
Test the complete prediction flow as it would happen in Django.
"""

import os
import sys
import django
from pathlib import Path
import uuid

# Add project root to Python path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

# Set up Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'accent_recognition.settings')
django.setup()

from django.core.files.storage import default_storage
from django.conf import settings

# Import the functions we need to test
from accent_app.views import _load_model, _extract_mfcc, _detect_pitch, _create_waveform_plot, _create_spectrogram_plot

def test_full_prediction():
    """Test the complete prediction flow."""
    print("Testing Full Prediction Flow")
    print("=" * 40)
    
    try:
        # 1. Load model
        print("1. Loading model...")
        model, label_encoder = _load_model()
        print(f"   SUCCESS: Model loaded with classes {list(label_encoder.classes_)}")
        
        # 2. Simulate file upload
        sample_file = Path('dataset/american/american_sample_01.wav')
        if not sample_file.exists():
            print(f"   ERROR: Sample file not found: {sample_file}")
            return
        
        print(f"2. Using sample file: {sample_file}")
        
        # 3. Save file like Django would
        temp_path = f"temp_{uuid.uuid4().hex[:8]}_test.wav"
        from django.core.files.base import ContentFile
        with open(sample_file, 'rb') as f:
            file_content = f.read()
        saved_path = default_storage.save(temp_path, ContentFile(file_content))
        full_path = Path(default_storage.path(saved_path))
        print(f"   File saved to: {full_path}")
        print(f"   File exists: {full_path.exists()}")
        
        # 4. Extract features
        print("3. Extracting MFCC features...")
        mfcc_features = _extract_mfcc(full_path)
        print(f"   MFCC shape: {mfcc_features.shape}")
        
        # 5. Normalize features
        print("4. Normalizing features...")
        from accent_app.views import _normalize_features
        mfcc_features = _normalize_features(mfcc_features)
        mfcc_features = mfcc_features.reshape(1, mfcc_features.shape[0], mfcc_features.shape[1])
        print(f"   Normalized shape: {mfcc_features.shape}")
        
        # 6. Make prediction
        print("5. Making prediction...")
        predictions = model.predict(mfcc_features)[0]
        predicted_class_idx = predictions.argmax()
        predicted_accent = str(label_encoder.classes_[predicted_class_idx])
        confidence = float(predictions[predicted_class_idx])
        print(f"   Predicted: {predicted_accent}")
        print(f"   Confidence: {confidence:.3f}")
        
        # 7. Detect pitch
        print("6. Detecting pitch...")
        pitch_category, avg_pitch = _detect_pitch(full_path)
        print(f"   Pitch: {pitch_category} ({avg_pitch:.1f} Hz)")
        
        # 8. Create visualizations
        print("7. Creating visualizations...")
        viz_timestamp = "20240404_210000"  # Fixed timestamp for testing
        viz_uuid = uuid.uuid4().hex[:8]
        
        # Create visualization paths
        waveform_filename = f"waveform_{viz_uuid}_{viz_timestamp}.png"
        spectrogram_filename = f"spectrogram_{viz_uuid}_{viz_timestamp}.png"
        
        waveform_path = Path("visualizations") / waveform_filename
        spectrogram_path = Path("visualizations") / spectrogram_filename
        
        # Ensure visualizations directory exists
        viz_dir = Path(default_storage.path("visualizations"))
        viz_dir.mkdir(exist_ok=True)
        
        # Generate plots
        waveform_full_path = default_storage.path(waveform_path)
        spectrogram_full_path = default_storage.path(spectrogram_path)
        
        _create_waveform_plot(full_path, waveform_full_path)
        _create_spectrogram_plot(full_path, spectrogram_full_path)
        
        print(f"   Waveform: {waveform_full_path} (exists: {Path(waveform_full_path).exists()})")
        print(f"   Spectrogram: {spectrogram_full_path} (exists: {Path(spectrogram_full_path).exists()})")
        
        # 9. Prepare results like Django view
        print("8. Preparing results...")
        results = {
            'predicted_accent': predicted_accent,
            'confidence': confidence,
            'pitch_category': pitch_category,
            'avg_pitch': avg_pitch,
            'all_probabilities': {
                str(accent): float(prob) 
                for accent, prob in zip(label_encoder.classes_, predictions)
            },
            'waveform_url': f"/media/{waveform_path}",
            'spectrogram_url': f"/media/{spectrogram_path}"
        }
        
        print(f"   Results prepared with keys: {list(results.keys())}")
        print(f"   Waveform URL: {results['waveform_url']}")
        print(f"   Spectrogram URL: {results['spectrogram_url']}")
        
        # 10. Clean up
        default_storage.delete(saved_path)
        print("   Temporary file cleaned up")
        
        print("\n" + "=" * 40)
        print("SUCCESS: Full prediction flow working!")
        print("The web interface should work correctly now.")
        print("=" * 40)
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_full_prediction()
