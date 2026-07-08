"""
Real-time accent prediction: preprocess (16 kHz, 3 s) + strong features + saved model.

Used by the REST endpoint ``POST /api/accent/predict/``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .ml_model import predict_accent_api_response


def predict_from_uploaded_file(uploaded_file) -> dict:
    """
    Save upload to a temp path, run pipeline, delete temp file.

    ``uploaded_file`` is a Django UploadedFile (or any file-like with ``chunks()``).
    """
    suffix = Path(getattr(uploaded_file, "name", "") or ".wav").suffix.lower()
    if suffix not in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".opus", ""):
        suffix = ".wav"
    fd, tmp = tempfile.mkstemp(suffix=suffix or ".wav")
    os.close(fd)
    try:
        with open(tmp, "wb") as out:
            if hasattr(uploaded_file, "chunks"):
                for chunk in uploaded_file.chunks():
                    out.write(chunk)
            else:
                out.write(uploaded_file.read())
        return predict_accent_api_response(tmp)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
