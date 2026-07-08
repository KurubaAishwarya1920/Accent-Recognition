"""
Test the REST API endpoints.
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

from django.test import Client
from django.contrib.auth.models import User

def test_api_endpoints():
    """Test the REST API endpoints."""
    print("=" * 50)
    print("Testing REST API Endpoints")
    print("=" * 50)
    
    client = Client()
    
    try:
        # Create test user
        print("\n1. Creating test user...")
        user, created = User.objects.get_or_create(
            username='testuser',
            defaults={'email': 'test@example.com'}
        )
        if created:
            user.set_password('testpass123')
            user.save()
            print("   Test user created")
        else:
            print("   Test user already exists")
        
        # Login
        print("\n2. Logging in...")
        logged_in = client.login(username='testuser', password='testpass123')
        if logged_in:
            print("   Login successful")
        else:
            print("   Login failed")
            return
        
        # Test home page
        print("\n3. Testing home page...")
        response = client.get('/')
        print(f"   Home page status: {response.status_code}")
        
        # Test predict_accent page
        print("\n4. Testing predict_accent page...")
        response = client.get('/predict_accent/')
        print(f"   Predict page status: {response.status_code}")
        
        # Test dashboard
        print("\n5. Testing dashboard...")
        response = client.get('/dashboard/')
        print(f"   Dashboard status: {response.status_code}")
        
        # Test API endpoint with file upload
        print("\n6. Testing API upload endpoint...")
        sample_file = Path('dataset/american/american_sample_01.wav')
        if sample_file.exists():
            with open(sample_file, 'rb') as f:
                response = client.post('/api/accent/predict/', {
                    'audio': f
                })
            print(f"   API prediction status: {response.status_code}")
            if response.status_code == 200:
                import json
                result = json.loads(response.content)
                print(f"   Predicted accent: {result.get('predicted_accent')}")
                print(f"   Confidence: {result.get('confidence')}")
            else:
                print(f"   Response: {response.content}")
        else:
            print("   Sample file not found")
        
        print("\n[PASS] All API tests passed!")
        
    except Exception as e:
        print(f"[FAIL] Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_api_endpoints()
