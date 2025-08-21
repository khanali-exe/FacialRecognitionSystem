#!/usr/bin/env python3
"""
Camera testing script for facial recognition system
"""

import cv2
import time

def test_camera(camera_index):
    """Test if a camera is available and working"""
    print(f"\n🔍 Testing camera index {camera_index}...")
    
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"❌ Camera {camera_index} is not available")
        return False
    
    # Try to read a frame
    ret, frame = cap.read()
    if not ret:
        print(f"❌ Camera {camera_index} cannot read frames")
        cap.release()
        return False
    
    # Get camera properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"✅ Camera {camera_index} is working!")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps:.1f}")
    
    cap.release()
    return True

def list_available_cameras():
    """List all available cameras"""
    print("🔍 SCANNING FOR AVAILABLE CAMERAS")
    print("=" * 40)
    
    available_cameras = []
    
    # Test first 10 camera indices
    for i in range(10):
        if test_camera(i):
            available_cameras.append(i)
    
    print(f"\n📊 RESULTS:")
    print(f"Found {len(available_cameras)} available camera(s): {available_cameras}")
    
    if available_cameras:
        print(f"\n💡 RECOMMENDATIONS:")
        print(f"- Use camera index {available_cameras[0]} as your default")
        if len(available_cameras) > 1:
            print(f"- You have {len(available_cameras)} cameras available")
            print(f"- Try different indices for external cameras")
    else:
        print("❌ No cameras found!")
        print("Please check your camera connections and drivers.")
    
    return available_cameras

def preview_camera(camera_index, duration=5):
    """Preview a camera for a few seconds"""
    print(f"\n📹 Previewing camera {camera_index} for {duration} seconds...")
    print("Press 'q' to quit early")
    
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"❌ Cannot open camera {camera_index}")
        return
    
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Cannot read from camera")
            break
        
        # Add camera info to frame
        cv2.putText(frame, f"Camera {camera_index}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show remaining time
        elapsed = time.time() - start_time
        remaining = max(0, duration - elapsed)
        cv2.putText(frame, f"Time: {remaining:.1f}s", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow(f'Camera {camera_index} Preview', frame)
        
        # Check for quit or timeout
        if cv2.waitKey(1) & 0xFF == ord('q') or elapsed >= duration:
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Preview finished")

def main():
    """Main function"""
    print("📹 CAMERA TESTING TOOL")
    print("=" * 50)
    
    while True:
        print("\nOptions:")
        print("1. List all available cameras")
        print("2. Preview a specific camera")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            available_cameras = list_available_cameras()
            
        elif choice == '2':
            try:
                camera_index = int(input("Enter camera index to preview: "))
                duration = int(input("Enter preview duration in seconds (default 5): ") or "5")
                preview_camera(camera_index, duration)
            except ValueError:
                print("❌ Invalid input. Please enter numbers only.")
        
        elif choice == '3':
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
