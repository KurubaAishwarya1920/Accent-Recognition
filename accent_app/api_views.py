"""
REST API views for accent recognition application.
"""

import uuid
import json
import numpy as np
from datetime import datetime
from pathlib import Path

from django.core.files.storage import default_storage
from django.utils import timezone
from django.conf import settings
from rest_framework import status
from rest_framework.decorators import api_view, permission_classes, parser_classes
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser

import tensorflow as tf
import librosa
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

from .realtime_predict import predict_from_uploaded_file
from .serializers import (
    AudioUploadSerializer,
    AccentPredictionResultSerializer,
    PredictionRequestSerializer,
    PredictionResultsSerializer,
    ErrorResponseSerializer,
)

# In-memory storage for file tracking (in production, use database)
uploaded_files = {}


@api_view(['POST'])
@permission_classes([IsAuthenticated])
@parser_classes([MultiPartParser, FormParser])
def upload_audio(request):
    """
    Upload audio file for accent analysis.
    
    POST /api/upload_audio/
    Content-Type: multipart/form-data
    """
    try:
        serializer = AudioUploadSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {
                    'success': False,
                    'error': 'Validation failed',
                    'message': serializer.errors
                },
                status=status.HTTP_400_BAD_REQUEST
            )
        
        audio_file = serializer.validated_data['audio']
        
        # Generate unique file ID
        file_id = str(uuid.uuid4())
        timestamp = timezone.now().strftime("%Y%m%d_%H%M%S")
        
        # Save file with unique name
        filename = f"api_uploads/{file_id}_{timestamp}_{audio_file.name}"
        saved_path = default_storage.save(filename, audio_file)
        full_path = Path(default_storage.path(saved_path))
        
        # Store file information
        uploaded_files[file_id] = {
            'filename': filename,
            'original_name': audio_file.name,
            'size': audio_file.size,
            'uploaded_at': timezone.now().isoformat(),
            'full_path': str(full_path),
            'processed': False,
            'results': None
        }
        
        return Response({
            'success': True,
            'file_id': file_id,
            'filename': audio_file.name,
            'size': audio_file.size,
            'uploaded_at': uploaded_files[file_id]['uploaded_at'],
            'message': 'Audio file uploaded successfully'
        }, status=status.HTTP_201_CREATED)
        
    except Exception as e:
        return Response(
            {
                'success': False,
                'error': 'Upload failed',
                'message': str(e)
            },
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )




def _extract_mfcc(audio_path, max_frames=400):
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


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def predict_accent(request):
    """
    Perform accent prediction on uploaded audio file.
    
    POST /api/predict/
    {
        "file_id": "uuid"
    }
    """
    try:
        serializer = PredictionRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {
                    'success': False,
                    'error': 'Validation failed',
                    'message': serializer.errors
                },
                status=status.HTTP_400_BAD_REQUEST
            )
        
        file_id = serializer.validated_data['file_id']
        
        # Check if file exists
        if file_id not in uploaded_files:
            return Response(
                {
                    'success': False,
                    'error': 'File not found',
                    'message': f'No file found with ID: {file_id}'
                },
                status=status.HTTP_404_NOT_FOUND
            )
        
        file_info = uploaded_files[file_id]
        
        # Check if already processed
        if file_info['processed']:
            return Response({
                'success': True,
                'message': 'File already processed',
                'results': file_info['results']
            }, status=status.HTTP_200_OK)
        
        # Process the file
        full_path = Path(file_info['full_path'])
        
        from .ml_model import predict_accent_bundle

        bundle = predict_accent_bundle(full_path)
        predicted_accent = bundle["slug"]
        confidence = float(bundle["confidence"])
        
        # Detect pitch
        pitch_category, avg_pitch = _detect_pitch(full_path)
        
        # Generate visualizations
        viz_timestamp = timezone.now().strftime("%Y%m%d_%H%M%S")
        viz_uuid = uuid.uuid4().hex[:8]
        
        # Create visualization paths
        waveform_filename = f"api_visualizations/waveform_{viz_uuid}_{viz_timestamp}.png"
        spectrogram_filename = f"api_visualizations/spectrogram_{viz_uuid}_{viz_timestamp}.png"
        
        # Create directories
        viz_dir = Path(default_storage.path("api_visualizations"))
        viz_dir.mkdir(exist_ok=True)
        
        # Generate plots
        waveform_path = default_storage.path(waveform_filename)
        spectrogram_path = default_storage.path(spectrogram_filename)
        
        _create_waveform_plot(full_path, waveform_path)
        _create_spectrogram_plot(full_path, spectrogram_path)
        
        # Prepare results
        results = {
            'accent': predicted_accent,
            'confidence': round(confidence, 3),
            'pitch': pitch_category,
            'spectrogram_url': f"/media/{spectrogram_filename}",
            'waveform_url': f"/media/{waveform_filename}",
            'avg_pitch_hz': round(avg_pitch, 2),
            "all_probabilities": bundle["probabilities"],
        }
        
        # Update file info
        uploaded_files[file_id]['processed'] = True
        uploaded_files[file_id]['results'] = results
        uploaded_files[file_id]['processed_at'] = timezone.now().isoformat()
        
        # Validate results
        result_serializer = AccentPredictionResultSerializer(data=results)
        if result_serializer.is_valid():
            return Response({
                'success': True,
                'message': 'Prediction completed successfully',
                'results': results,
                'processed_at': uploaded_files[file_id]['processed_at']
            }, status=status.HTTP_200_OK)
        else:
            return Response({
                'success': True,
                'message': 'Prediction completed but result format issues',
                'results': results,
                'validation_errors': result_serializer.errors
            }, status=status.HTTP_200_OK)
        
    except FileNotFoundError as e:
        return Response(
            {
                'success': False,
                'error': 'Model not found',
                'message': 'Please train the model first using train_model.py'
            },
            status=status.HTTP_503_SERVICE_UNAVAILABLE
        )
    except Exception as e:
        return Response(
            {
                'success': False,
                'error': 'Prediction failed',
                'message': str(e)
            },
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def get_results(request, file_id):
    """
    Get prediction results for a specific file.
    
    GET /api/results/{file_id}/
    """
    try:
        if file_id not in uploaded_files:
            return Response(
                {
                    'success': False,
                    'error': 'File not found',
                    'message': f'No file found with ID: {file_id}'
                },
                status=status.HTTP_404_NOT_FOUND
            )
        
        file_info = uploaded_files[file_id]
        
        if not file_info['processed']:
            return Response({
                'success': False,
                'error': 'Not processed',
                'message': 'File has not been processed yet. Use /api/predict/ endpoint first.',
                'file_info': {
                    'filename': file_info['original_name'],
                    'uploaded_at': file_info['uploaded_at'],
                    'processed': file_info['processed']
                }
            }, status=status.HTTP_400_BAD_REQUEST)
        
        return Response({
            'success': True,
            'results': file_info['results'],
            'file_info': {
                'filename': file_info['original_name'],
                'size': file_info['size'],
                'uploaded_at': file_info['uploaded_at'],
                'processed_at': file_info.get('processed_at')
            }
        }, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response(
            {
                'success': False,
                'error': 'Failed to retrieve results',
                'message': str(e)
            },
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['DELETE'])
@permission_classes([IsAuthenticated])
def delete_file(request, file_id):
    """
    Delete uploaded file and its results.
    
    DELETE /api/files/{file_id}/
    """
    try:
        if file_id not in uploaded_files:
            return Response(
                {
                    'success': False,
                    'error': 'File not found',
                    'message': f'No file found with ID: {file_id}'
                },
                status=status.HTTP_404_NOT_FOUND
            )
        
        file_info = uploaded_files[file_id]
        
        # Delete physical file
        try:
            default_storage.delete(file_info['filename'])
        except Exception:
            pass  # File might already be deleted
        
        # Remove from tracking
        del uploaded_files[file_id]
        
        return Response({
            'success': True,
            'message': 'File deleted successfully'
        }, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response(
            {
                'success': False,
                'error': 'Deletion failed',
                'message': str(e)
            },
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(["POST"])
@permission_classes([AllowAny])
@parser_classes([MultiPartParser, FormParser])
def accent_predict_realtime(request):
    """
    Real-time accent prediction (single request).

    **POST** ``/api/accent/predict/`` — ``multipart/form-data`` with field ``audio`` or ``file``.

    Pipeline: resample to 16 kHz mono → trim/pad to 3 s → strong librosa features →
    saved scaler + ``accent_model.h5`` → softmax over accent classes.

    Response::

        {
            "predicted_accent": "American",
            "confidence": 0.92,
            "all_probabilities": {"American": 0.72, "Australian": 0.05, ...}
        }
    """
    upload = request.FILES.get("audio") or request.FILES.get("file")
    if not upload:
        return Response(
            {
                "error": "missing_file",
                "detail": "Send multipart field `audio` or `file` with the recording.",
            },
            status=status.HTTP_400_BAD_REQUEST,
        )
    try:
        payload = predict_from_uploaded_file(upload)
        return Response(payload, status=status.HTTP_200_OK)
    except FileNotFoundError as exc:
        return Response(
            {
                "error": "model_not_ready",
                "detail": str(exc),
            },
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    except ValueError as exc:
        return Response(
            {"error": "invalid_input", "detail": str(exc)},
            status=status.HTTP_400_BAD_REQUEST,
        )
    except Exception as exc:
        return Response(
            {"error": "prediction_failed", "detail": str(exc)},
            status=status.HTTP_400_BAD_REQUEST,
        )
