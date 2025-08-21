#!/usr/bin/env python3
"""
Test script to verify facial recognition system installation
"""

import sys
import importlib

def test_imports():
    """Test if all required packages can be imported"""
    print("🔍 Testing package imports...")
    
    required_packages = [
        ('cv2', 'OpenCV'),
        ('numpy', 'NumPy'),
        ('sklearn', 'scikit-learn'),
        ('face_recognition', 'face_recognition'),
        ('pickle', 'pickle (built-in)'),
        ('json', 'json (built-in)'),
        ('os', 'os (built-in)'),
        ('datetime', 'datetime (built-in)')
    ]
    
    failed_imports = []
    
    for package, name in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {name}")
        except ImportError as e:
            print(f"✗ {name}: {e}")
            failed_imports.append(name)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        print("Please install missing packages:")
        print("pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All packages imported successfully!")
        return True

def test_webcam():
    """Test if webcam can be accessed"""
    print("\n📹 Testing webcam access...")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("✗ Could not open webcam")
            return False
        
        # Try to read a frame
        ret, frame = cap.read()
        if not ret:
            print("✗ Could not read from webcam")
            cap.release()
            return False
        
        # Get camera properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"✓ Webcam accessible")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.1f}")
        
        cap.release()
        return True
        
    except Exception as e:
        print(f"✗ Webcam test failed: {e}")
        return False

def test_face_recognition():
    """Test if face_recognition library works"""
    print("\n🤖 Testing face recognition library...")
    
    try:
        import face_recognition
        import numpy as np
        
        # Create a dummy image (1x1 pixel)
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Test face detection
        face_locations = face_recognition.face_locations(dummy_image)
        
        # Test face encoding (should return empty list for dummy image)
        face_encodings = face_recognition.face_encodings(dummy_image)
        
        print("✓ face_recognition library working correctly")
        return True
        
    except Exception as e:
        print(f"✗ face_recognition test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 FACIAL RECOGNITION SYSTEM - INSTALLATION TEST")
    print("=" * 50)
    
    # Test imports
    imports_ok = test_imports()
    
    # Test webcam
    webcam_ok = test_webcam()
    
    # Test face recognition
    face_rec_ok = test_face_recognition()
    
    print("\n" + "=" * 50)
    print("📊 TEST RESULTS")
    print("=" * 50)
    
    if imports_ok and webcam_ok and face_rec_ok:
        print("🎉 ALL TESTS PASSED!")
        print("✅ Your system is ready to run the facial recognition project")
        print("\n🚀 To start the application, run:")
        print("   python facial_recognition_project.py")
    else:
        print("❌ SOME TESTS FAILED")
        print("\n🔧 Troubleshooting:")
        
        if not imports_ok:
            print("- Install missing packages: pip install -r requirements.txt")
        
        if not webcam_ok:
            print("- Check if webcam is connected and not in use by another application")
            print("- Try restarting your computer")
        
        if not face_rec_ok:
            print("- Reinstall face_recognition: pip uninstall face_recognition && pip install face_recognition")
            print("- On Windows, try: pip install dlib-binary")

if __name__ == "__main__":
    main()
