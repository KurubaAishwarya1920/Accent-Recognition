"""
Debug prediction flow to see what's happening.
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

from django.core.files.storage import default_storage
from django.conf import settings

def debug_media_paths():
    """Debug media file paths and storage."""
    print("DEBUG: Media Configuration")
    print("=" * 40)
    print(f"MEDIA_URL: {settings.MEDIA_URL}")
    print(f"MEDIA_ROOT: {settings.MEDIA_ROOT}")
    print(f"Default storage: {default_storage}")
    
    # Check if media directory exists
    media_root = Path(settings.MEDIA_ROOT)
    print(f"Media root exists: {media_root.exists()}")
    print(f"Media root path: {media_root}")
    
    # Check visualizations directory
    viz_dir = media_root / "visualizations"
    print(f"Visualizations dir exists: {viz_dir.exists()}")
    
    if not viz_dir.exists():
        print("Creating visualizations directory...")
        viz_dir.mkdir(exist_ok=True)
        print(f"Created: {viz_dir}")
    
    # Test saving a file
    test_file = viz_dir / "test.txt"
    try:
        with open(test_file, 'w') as f:
            f.write("test")
        print(f"Test file created: {test_file.exists()}")
        test_file.unlink()  # Clean up
    except Exception as e:
        print(f"Error creating test file: {e}")

if __name__ == "__main__":
    debug_media_paths()
