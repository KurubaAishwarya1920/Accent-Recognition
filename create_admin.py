"""
Create admin user for Django admin panel.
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

from django.contrib.auth.models import User

def create_admin_user():
    """Create admin user with default credentials."""
    
    # Default admin credentials
    username = 'admin'
    email = 'admin@accentrecognition.com'
    password = 'admin123'
    
    try:
        # Check if user already exists
        if User.objects.filter(username=username).exists():
            print(f"Admin user '{username}' already exists!")
            print("Username: admin")
            print("Password: admin123")
            return
        
        # Create admin user
        user = User.objects.create_superuser(
            username=username,
            email=email,
            password=password
        )
        
        print(f"SUCCESS: Admin user created successfully!")
        print(f"Username: {username}")
        print(f"Password: {password}")
        print(f"Email: {email}")
        print()
        print("You can now access the admin panel at:")
        print("http://localhost:8000/admin/")
        print()
        print("Use these credentials to log in.")
        
    except Exception as e:
        print(f"ERROR: Could not create admin user: {e}")

if __name__ == "__main__":
    create_admin_user()
