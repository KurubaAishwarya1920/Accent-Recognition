import uuid
import pickle
import numpy as np
from pathlib import Path

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import LoginView
from django.core.files.storage import default_storage
from django.shortcuts import redirect, render
from django.utils import timezone
from django.views.decorators.http import require_http_methods
from django.http import JsonResponse

import librosa
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

from .feature_extraction import detect_pitch
from .forms import AccentLoginForm, AccentUserCreationForm
from .models import AudioFile


def home(request):
    return render(request, "home.html")


class AccentLoginView(LoginView):
    """Session-based login via django.contrib.auth."""

    template_name = "login.html"
    authentication_form = AccentLoginForm
    redirect_authenticated_user = True


@require_http_methods(["GET", "POST"])
def register_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    if request.method == "POST":
        form = AccentUserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, "Account created. Welcome!")
            return redirect("dashboard")
    else:
        form = AccentUserCreationForm()
    return render(request, "register.html", {"form": form})


@login_required
def dashboard(request):
    return render(request, "dashboard.html")


@login_required
@require_http_methods(["GET", "POST"])
def upload_audio(request):
    if request.method == "POST":
        audio = request.FILES.get("audio")
        if not audio:
            messages.error(request, "Please choose a .wav file or record audio first.")
            return render(request, "upload_audio.html")
        ext = Path(audio.name).suffix.lower()
        if ext != ".wav":
            messages.error(request, "Only .wav files are accepted.")
            return render(request, "upload_audio.html")
        obj = AudioFile.objects.create(file=audio)
        file_path = obj.file.path
        try:
            from .ml_model import predict_accent_bundle

            bundle = predict_accent_bundle(file_path)
            result = bundle["display"]
            pitch = detect_pitch(file_path)
        except Exception as e:
            messages.error(request, f"Prediction failed: {e}")
            return render(request, "upload_audio.html")
        return render(
            request,
            "result.html",
            {
                "result": result,
                "pitch": pitch,
                "file": obj.file.url,
                "accent_probs": bundle["probabilities_percent"],
                "accent_confidence_pct": round(bundle["confidence"] * 100.0, 2),
            },
        )
    return render(request, "upload_audio.html")


def _load_model():
    """
    Legacy MFCC-model loader (4-class). Prefer ``ml_model.predict_accent_bundle`` for
    the current strong-feature pipeline (5 accents + scaler).
    """
    model_path = Path(__file__).resolve().parent.parent / "ml_models" / "accent_model.h5"

    if not model_path.exists():
        raise FileNotFoundError("Model not found. Please train the model first.")

    from tensorflow import keras

    model = keras.models.load_model(model_path)

    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(
        ["american", "australian", "british", "canadian", "indian"]
    )

    return model, label_encoder


def _extract_mfcc(audio_path, max_frames=396):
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


def _detect_pitch(audio_path):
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
    # Typical male speech: 85-180 Hz, female speech: 165-255 Hz
    threshold = 140  # Hz
    pitch_category = "high" if avg_pitch > threshold else "low"
    
    return pitch_category, avg_pitch


def _normalize_features(mfcc_features, scaler=None):
    """Normalize MFCC features."""
    if scaler is None:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        # Fit on dummy data - in production, you'd save the scaler during training
        dummy_data = np.random.randn(1000, mfcc_features.shape[1])
        scaler.fit(dummy_data)
    
    # Normalize
    normalized = scaler.transform(mfcc_features)
    return normalized


def _create_waveform_plot(audio_path, output_path):
    """Create and save waveform visualization."""
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    plt.figure(figsize=(12, 4))
    
    # Create time axis
    duration = len(y) / sr
    time = np.linspace(0, duration, len(y))
    
    # Plot waveform
    plt.plot(time, y, color='#2563eb', linewidth=0.5, alpha=0.8)
    plt.title('Audio Waveform', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Amplitude', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, duration)
    
    # Style the plot
    plt.gca().set_facecolor('#f8fafc')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path


def _create_spectrogram_plot(audio_path, output_path):
    """Create and save spectrogram visualization."""
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    plt.figure(figsize=(12, 6))
    
    # Compute spectrogram
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    
    # Plot spectrogram
    img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', cmap='viridis')
    plt.colorbar(img, format='%+2.0f dB', label='Magnitude (dB)')
    plt.title('Audio Spectrogram', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Frequency (Hz)', fontsize=12)
    
    # Style the plot
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path


@login_required
@require_http_methods(["GET", "POST"])
def predict_accent(request):
    """Predict accent from uploaded audio file."""
    if request.method == "GET":
        return render(request, "predict_accent.html")
    
    try:
        if "audio" not in request.FILES:
            messages.error(request, "Please upload an audio file.")
            return render(request, "predict_accent.html")
        
        uploaded_file = request.FILES["audio"]
        
        # Validate file type
        if not uploaded_file.name.lower().endswith(('.wav', '.mp3', '.m4a')):
            messages.error(request, "Please upload a valid audio file (.wav, .mp3, .m4a).")
            return render(request, "predict_accent.html")
        
        # Save temporary file
        temp_path = f"temp_{uuid.uuid4().hex[:8]}_{uploaded_file.name}"
        with uploaded_file.open('rb') as f:
            file_content = f.read()
        from django.core.files.base import ContentFile
        saved_path = default_storage.save(temp_path, ContentFile(file_content))
        full_path = Path(default_storage.path(saved_path))
        
        try:
            from .ml_model import predict_accent_bundle

            print("DEBUG: Making prediction (strong features + saved scaler)...")
            bundle = predict_accent_bundle(full_path)
            predicted_accent = bundle["slug"]
            confidence = round(bundle["confidence"] * 100.0, 2)
            probs_frac = bundle["probabilities"]

            print(f"DEBUG: Prediction — {predicted_accent} ({confidence:.1f}% conf)")
            
            # Detect pitch
            print(f"DEBUG: Detecting pitch...")
            pitch_category, avg_pitch = _detect_pitch(full_path)
            print(f"DEBUG: Pitch detected - {pitch_category} ({avg_pitch:.1f} Hz)")
            
            # Generate visualizations
            viz_timestamp = timezone.now().strftime("%Y%m%d_%H%M%S")
            viz_uuid = uuid.uuid4().hex[:8]
            
            # Create visualization paths
            waveform_filename = f"waveform_{viz_uuid}_{viz_timestamp}.png"
            spectrogram_filename = f"spectrogram_{viz_uuid}_{viz_timestamp}.png"
            
            waveform_path = Path("visualizations") / waveform_filename
            spectrogram_path = Path("visualizations") / spectrogram_filename
            
            # Create visualizations directory
            viz_dir = Path(default_storage.path("visualizations"))
            viz_dir.mkdir(exist_ok=True)
            
            # Generate plots
            _create_waveform_plot(full_path, default_storage.path(waveform_path))
            _create_spectrogram_plot(full_path, default_storage.path(spectrogram_path))
            
            # Prepare results (bar chart uses 0–100 %)
            results = {
                "predicted_accent": predicted_accent,
                "confidence": confidence,
                "pitch_category": pitch_category,
                "avg_pitch": avg_pitch,
                "all_probabilities": {
                    k: round(v * 100.0, 2) for k, v in probs_frac.items()
                },
                "waveform_url": f"/media/{waveform_path}",
                "spectrogram_url": f"/media/{spectrogram_path}",
            }
            
            # Clean up temp file
            default_storage.delete(saved_path)
            
            return render(request, "result.html", {
                'results': results,
                'filename': uploaded_file.name
            })
            
        except Exception as e:
            # Clean up temp file on error
            if default_storage.exists(saved_path):
                default_storage.delete(saved_path)
            raise e
            
    except FileNotFoundError:
        messages.error(
            request,
            "Model not found. Run: python extract_features_dataset.py && "
            "python train_accent_advanced.py",
        )
        return render(request, "predict_accent.html")
    except Exception as e:
        messages.error(request, f"Error processing audio: {str(e)}")
        return render(request, "predict_accent.html")


@login_required
def predict_accent_api(request):
    """API endpoint for accent prediction."""
    if request.method != "POST":
        return JsonResponse({'error': 'Only POST requests allowed'}, status=405)
    
    try:
        if "audio" not in request.FILES:
            return JsonResponse({'error': 'No audio file provided'}, status=400)
        
        uploaded_file = request.FILES["audio"]
        
        # Save temporary file
        temp_path = f"temp_{uuid.uuid4().hex[:8]}_{uploaded_file.name}"
        with uploaded_file.open('rb') as f:
            file_content = f.read()
        from django.core.files.base import ContentFile
        saved_path = default_storage.save(temp_path, ContentFile(file_content))
        full_path = Path(default_storage.path(saved_path))
        
        try:
            from .ml_model import predict_accent_bundle

            bundle = predict_accent_bundle(full_path)
            predicted_accent = bundle["slug"]
            confidence = float(bundle["confidence"])

            pitch_category, avg_pitch = _detect_pitch(full_path)

            results = {
                "predicted_accent": predicted_accent,
                "confidence": confidence,
                "pitch_category": pitch_category,
                "avg_pitch": avg_pitch,
                "all_probabilities": bundle["probabilities"],
            }
            
            # Clean up temp file
            default_storage.delete(saved_path)
            
            return JsonResponse({'success': True, 'results': results})
            
        except Exception as e:
            # Clean up temp file on error
            if default_storage.exists(saved_path):
                default_storage.delete(saved_path)
            raise e
            
    except FileNotFoundError:
        return JsonResponse({'error': 'Model not found. Please train the model first'}, status=404)
    except Exception as e:
        return JsonResponse({'error': f'Error processing audio: {str(e)}'}, status=500)
