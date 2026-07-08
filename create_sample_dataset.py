"""
Generate sample audio files for accent recognition training.
Creates synthetic audio samples with different characteristics for each accent.
"""

import numpy as np
import soundfile as sf
from pathlib import Path
import librosa

def generate_accent_sample(accent_type, sample_id, duration=3.0, sample_rate=16000):
    """
    Generate synthetic audio sample with accent-like characteristics.
    
    Args:
        accent_type: Type of accent (american, australian, british, indian)
        sample_id: Sample identifier
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
    
    Returns:
        Audio signal as numpy array
    """
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Base frequency patterns for different accents
    accent_params = {
        'american': {
            'base_freq': 150,      # Lower base frequency
            'formant_shift': 0.9,  # Slightly lower formants
            'tempo': 1.0,          # Normal tempo
            'vibrato': 0.02        # Light vibrato
        },
        'australian': {
            'base_freq': 160,      # Slightly higher base
            'formant_shift': 1.1,  # Higher formants
            'tempo': 1.1,          # Faster tempo
            'vibrato': 0.03        # More vibrato
        },
        'british': {
            'base_freq': 145,      # Lower base frequency
            'formant_shift': 0.85, # Lower formants
            'tempo': 0.95,         # Slower tempo
            'vibrato': 0.015       # Less vibrato
        },
        'indian': {
            'base_freq': 170,      # Higher base frequency
            'formant_shift': 1.15, # Higher formants
            'tempo': 1.05,         # Slightly faster
            'vibrato': 0.025       # Moderate vibrato
        }
    }
    
    params = accent_params[accent_type]
    
    # Generate fundamental frequency with vibrato
    fundamental = params['base_freq'] * (1 + params['vibrato'] * np.sin(2 * np.pi * 5 * t))
    
    # Add harmonics
    signal = np.zeros_like(t)
    for harmonic in [1, 2, 3, 4]:
        harmonic_freq = fundamental * harmonic
        amplitude = 1.0 / harmonic  # Decreasing amplitude for higher harmonics
        signal += amplitude * np.sin(2 * np.pi * harmonic_freq * t)
    
    # Add formant-like resonances
    formant_freqs = [500, 1500, 2500]  # Typical formant frequencies
    for i, freq in enumerate(formant_freqs):
        freq *= params['formant_shift']
        signal += 0.3 * np.sin(2 * np.pi * freq * t) * np.exp(-t/duration)
    
    # Add speech-like envelope (amplitude modulation)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * t * params['tempo'])
    signal *= envelope
    
    # Add some noise for realism
    noise = 0.05 * np.random.randn(len(t))
    signal += noise
    
    # Apply fade in/out to avoid clicks
    fade_samples = int(0.1 * sample_rate)  # 100ms fade
    fade_in = np.linspace(0, 1, fade_samples)
    fade_out = np.linspace(1, 0, fade_samples)
    
    signal[:fade_samples] *= fade_in
    signal[-fade_samples:] *= fade_out
    
    # Normalize to prevent clipping
    signal = signal / np.max(np.abs(signal)) * 0.8
    
    return signal

def create_dataset():
    """Create sample audio dataset for training."""
    dataset_dir = Path("dataset")
    accents = ['american', 'australian', 'british', 'indian']
    samples_per_accent = 10  # Generate 10 samples per accent
    
    print("Creating sample audio dataset...")
    
    for accent in accents:
        accent_dir = dataset_dir / accent
        accent_dir.mkdir(exist_ok=True)
        
        print(f"Generating {samples_per_accent} samples for {accent} accent...")
        
        for i in range(samples_per_accent):
            # Generate audio with slight variations
            duration = np.random.uniform(2.5, 4.0)  # Variable duration
            signal = generate_accent_sample(accent, i, duration)
            
            # Save as WAV file
            filename = f"{accent}_sample_{i+1:02d}.wav"
            filepath = accent_dir / filename
            
            # Save using soundfile
            sf.write(str(filepath), signal, 16000)
            print(f"  Created: {filename}")
    
    print("\nDataset creation complete!")
    print(f"Total samples: {len(accents) * samples_per_accent}")
    
    # Verify files were created
    total_files = 0
    for accent in accents:
        accent_dir = dataset_dir / accent
        files = list(accent_dir.glob("*.wav"))
        total_files += len(files)
        print(f"{accent}: {len(files)} files")
    
    print(f"\nTotal files created: {total_files}")

if __name__ == "__main__":
    create_dataset()
