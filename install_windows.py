#!/usr/bin/env python3
"""
Windows-specific installation script for facial recognition system
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a pip command and handle errors"""
    print(f"\n🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} successful")
            return True
        else:
            print(f"❌ {description} failed:")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ Error during {description}: {e}")
        return False

def install_packages_windows():
    """Install packages with Windows-specific handling"""
    print("🪟 WINDOWS INSTALLATION SCRIPT")
    print("=" * 50)
    
    # Step 1: Upgrade pip
    print("\n📦 Step 1: Upgrading pip...")
    run_command("python -m pip install --upgrade pip", "Pip upgrade")
    
    # Step 2: Install numpy first (required for other packages)
    print("\n📦 Step 2: Installing NumPy...")
    if not run_command("pip install numpy>=1.21.0", "NumPy installation"):
        print("❌ NumPy installation failed. Trying alternative...")
        run_command("pip install numpy", "NumPy installation (alternative)")
    
    # Step 3: Install OpenCV
    print("\n📦 Step 3: Installing OpenCV...")
    run_command("pip install opencv-python>=4.8.0", "OpenCV installation")
    
    # Step 4: Try to install scikit-learn with pre-built wheels
    print("\n📦 Step 4: Installing scikit-learn...")
    if not run_command("pip install scikit-learn>=1.2.0", "scikit-learn installation"):
        print("❌ Standard scikit-learn installation failed.")
        print("🔄 Trying alternative installation methods...")
        
        # Try installing from wheels
        if not run_command("pip install --only-binary=scikit-learn scikit-learn", "scikit-learn binary installation"):
            print("❌ Binary installation failed. Trying older version...")
            run_command("pip install scikit-learn==1.1.3", "scikit-learn older version")
    
    # Step 5: Install dlib (this is often the trickiest part)
    print("\n📦 Step 5: Installing dlib...")
    if not run_command("pip install dlib-binary", "dlib-binary installation"):
        print("❌ dlib-binary failed. Trying standard dlib...")
        if not run_command("pip install dlib", "dlib installation"):
            print("❌ Standard dlib failed. Trying alternative...")
            run_command("pip install cmake", "CMake installation")
            run_command("pip install dlib", "dlib installation (with CMake)")
    
    # Step 6: Install face_recognition
    print("\n📦 Step 6: Installing face_recognition...")
    run_command("pip install face-recognition>=1.3.0", "face_recognition installation")
    
    print("\n" + "=" * 50)
    print("📊 INSTALLATION SUMMARY")
    print("=" * 50)
    
    # Test imports
    test_imports()

def test_imports():
    """Test if all packages can be imported"""
    print("\n🧪 Testing package imports...")
    
    packages_to_test = [
        ('numpy', 'NumPy'),
        ('cv2', 'OpenCV'),
        ('sklearn', 'scikit-learn'),
        ('face_recognition', 'face_recognition')
    ]
    
    failed_packages = []
    
    for package, name in packages_to_test:
        try:
            __import__(package)
            print(f"✅ {name}")
        except ImportError as e:
            print(f"❌ {name}: {e}")
            failed_packages.append(name)
    
    if failed_packages:
        print(f"\n❌ Failed packages: {', '.join(failed_packages)}")
        print("\n🔧 Troubleshooting suggestions:")
        
        if 'scikit-learn' in failed_packages:
            print("- Install Visual Studio Build Tools: https://visualstudio.microsoft.com/visual-cpp-build-tools/")
            print("- Or try: pip install --only-binary=scikit-learn scikit-learn")
        
        if 'face_recognition' in failed_packages:
            print("- Try: pip install dlib-binary")
            print("- Or install CMake first: pip install cmake")
        
        if 'dlib' in failed_packages:
            print("- Install Visual Studio Build Tools")
            print("- Or try: pip install dlib-binary")
        
        return False
    else:
        print("\n🎉 All packages imported successfully!")
        print("✅ Your facial recognition system is ready to use!")
        return True

def main():
    """Main installation function"""
    print("🚀 FACIAL RECOGNITION SYSTEM - WINDOWS INSTALLER")
    print("=" * 60)
    
    # Check if we're on Windows
    if os.name != 'nt':
        print("⚠ This script is designed for Windows systems.")
        print("For other operating systems, use: pip install -r requirements.txt")
        return
    
    # Run the installation
    install_packages_windows()
    
    print("\n" + "=" * 60)
    print("🎯 NEXT STEPS")
    print("=" * 60)
    print("1. If all packages imported successfully, you can run:")
    print("   python test_installation.py")
    print("2. Then start the facial recognition system:")
    print("   python facial_recognition_project.py")
    print("\n3. If some packages failed, try the troubleshooting suggestions above.")
    print("4. You may need to install Visual Studio Build Tools for some packages.")

if __name__ == "__main__":
    main()
