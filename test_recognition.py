import cv2
import numpy as np
import os
import json

def test_recognition():
    """Test the facial recognition system"""
    print("🔍 Testing Facial Recognition System...")
    
    # Check if model exists
    model_path = "opencv_face_model.yml"
    names_path = "known_names.json"
    
    if not os.path.exists(model_path):
        print("❌ No trained model found!")
        return
    
    if not os.path.exists(names_path):
        print("❌ No known names file found!")
        return
    
    # Load the model
    face_recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_recognizer.read(model_path)
    
    # Load known names
    with open(names_path, 'r') as f:
        known_names = json.load(f)
    
    print(f"✓ Loaded model with {len(known_names)} known people: {', '.join(known_names)}")
    
    # Load face cascade
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return
    
    print("\n🎥 Testing recognition... Press 'q' to quit")
    print("📊 Confidence threshold: 120")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))
            face_roi = cv2.equalizeHist(face_roi)
            
            # Predict
            label, confidence = face_recognizer.predict(face_roi)
            
            # Determine name and color
            if confidence < 120:
                name = known_names[label] if label < len(known_names) else "Unknown"
                color = (0, 255, 0)  # Green
                status = "RECOGNIZED"
            else:
                name = "Unknown"
                color = (0, 0, 255)  # Red
                status = "NOT RECOGNIZED"
            
            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y-60), (x+w, y), color, cv2.FILLED)
            cv2.putText(frame, name, (x+6, y-40), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"Conf: {confidence:.1f}", (x+6, y-20), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(frame, status, (x+6, y-5), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.4, (255, 255, 255), 1)
        
        # Display info
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Recognition Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_recognition()
