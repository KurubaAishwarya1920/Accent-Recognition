"""
API serializers for accent recognition application.
"""

from rest_framework import serializers


class AudioUploadSerializer(serializers.Serializer):
    """Serializer for audio file upload."""
    audio = serializers.FileField(
        required=True,
        help_text="Audio file (WAV, MP3, M4A formats supported)"
    )
    
    def validate_audio(self, value):
        """Validate audio file format and size."""
        # Check file size (max 10MB)
        if value.size > 10 * 1024 * 1024:
            raise serializers.ValidationError("File size must be less than 10MB")
        
        # Check file extension
        valid_extensions = ['.wav', '.mp3', '.m4a']
        file_extension = value.name.lower().split('.')[-1]
        if f'.{file_extension}' not in valid_extensions:
            raise serializers.ValidationError(
                f"Unsupported file format. Supported formats: {', '.join(valid_extensions)}"
            )
        
        return value


class AccentPredictionResultSerializer(serializers.Serializer):
    """Serializer for accent prediction results."""
    accent = serializers.CharField(
        required=True,
        help_text="Predicted accent (american, australian, british, indian)"
    )
    confidence = serializers.FloatField(
        required=True,
        min_value=0.0,
        max_value=1.0,
        help_text="Confidence score (0.0 to 1.0)"
    )
    pitch = serializers.CharField(
        required=True,
        help_text="Pitch category (high, low, unknown)"
    )
    spectrogram_url = serializers.URLField(
        required=False,
        allow_blank=True,
        help_text="URL to spectrogram visualization"
    )
    waveform_url = serializers.URLField(
        required=False,
        allow_blank=True,
        help_text="URL to waveform visualization"
    )
    avg_pitch_hz = serializers.FloatField(
        required=False,
        help_text="Average pitch frequency in Hz"
    )
    all_probabilities = serializers.DictField(
        required=False,
        help_text="All accent probabilities"
    )


class PredictionRequestSerializer(serializers.Serializer):
    """Serializer for prediction request with file reference."""
    file_id = serializers.CharField(
        required=True,
        help_text="File ID returned from upload endpoint"
    )


class PredictionResultsSerializer(serializers.Serializer):
    """Serializer for retrieving prediction results."""
    success = serializers.BooleanField(default=True)
    results = AccentPredictionResultSerializer()
    message = serializers.CharField(required=False, allow_blank=True)
    timestamp = serializers.DateTimeField(read_only=True)


class ErrorResponseSerializer(serializers.Serializer):
    """Serializer for error responses."""
    success = serializers.BooleanField(default=False)
    error = serializers.CharField(required=True)
    message = serializers.CharField(required=False)
    timestamp = serializers.DateTimeField(read_only=True)
