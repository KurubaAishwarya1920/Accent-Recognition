"""
Check the actual frame count used during training.
"""

import librosa
import numpy as np
from pathlib import Path

def check_frame_count():
    """Check the frame count of sample audio files."""
    accents = ['american', 'australian', 'british', 'indian']
    
    print("Checking frame counts for sample audio files...")
    
    frame_counts = []
    for accent in accents:
        sample_file = Path(f'dataset/{accent}/{accent}_sample_01.wav')
        
        if sample_file.exists():
            y, sr = librosa.load(sample_file, sr=16000, mono=True)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=160)
            frame_count = mfcc.shape[1]
            frame_counts.append(frame_count)
            
            print(f"{accent}: {frame_count} frames (duration: {len(y)/sr:.2f}s)")
        else:
            print(f"{accent}: File not found")
    
    if frame_counts:
        print(f"\nFrame counts: {frame_counts}")
        print(f"Min frames: {min(frame_counts)}")
        print(f"Max frames: {max(frame_counts)}")
        print(f"Average frames: {np.mean(frame_counts):.1f}")
        
        # The model was likely trained with min(frame_counts) or a specific value
        recommended_frames = min(frame_counts)
        print(f"\nRecommended max_frames for testing: {recommended_frames}")

if __name__ == "__main__":
    check_frame_count()
