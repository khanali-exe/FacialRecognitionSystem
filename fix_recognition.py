import cv2
import numpy as np
import os
import json
import shutil

def fix_recognition_system():
    """Fix the facial recognition system by retraining with better parameters"""
    print("🔧 Fixing Facial Recognition System...")
    
    # Step 1: Backup existing model
    if os.path.exists("opencv_face_model.yml"):
        shutil.copy("opencv_face_model.yml", "opencv_face_model_backup.yml")
        print("✓ Backed up existing model")
    
    if os.path.exists("known_names.json"):
        shutil.copy("known_names.json", "known_names_backup.json")
        print("✓ Backed up existing names")
    
    # Step 2: Create new recognizer with better parameters
    face_recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=2, neighbors=16, grid_x=8, grid_y=8, threshold=100.0
    )
    
    # Step 3: Load face cascade
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    # Step 4: Prepare training data
    training_data_path = "training_data/"
    faces = []
    labels = []
    label_id = 0
    known_names = []
    
    print("\n📊 Processing training data...")
    
    for person_name in os.listdir(training_data_path):
        person_dir = os.path.join(training_data_path, person_name)
        if os.path.isdir(person_dir):
            print(f"Processing {person_name}...")
            known_names.append(person_name)
            
            image_files = [f for f in os.listdir(person_dir) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            print(f"  Found {len(image_files)} images for {person_name}")
            
            for image_file in image_files:
                image_path = os.path.join(person_dir, image_file)
                
                # Load image
                img = cv2.imread(image_path)
                if img is None:
                    continue
                    
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # Detect faces in the image
                detected_faces = face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=5, 
                    minSize=(30, 30),
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
                
                for (x, y, w, h) in detected_faces:
                    face_roi = gray[y:y+h, x:x+w]
                    # Resize to standard size and apply histogram equalization
                    face_roi = cv2.resize(face_roi, (100, 100))
                    face_roi = cv2.equalizeHist(face_roi)  # Improve contrast
                    faces.append(face_roi)
                    labels.append(label_id)
            
            label_id += 1
    
    if not faces:
        print("❌ No training data found!")
        return
    
    print(f"✓ Found {len(faces)} face samples from {len(known_names)} people")
    
    # Step 5: Train the model
    print("\n🤖 Training new model...")
    faces = np.array(faces, dtype=np.uint8)
    labels = np.array(labels, dtype=np.int32)
    
    face_recognizer.train(faces, labels)
    
    # Step 6: Save the model
    face_recognizer.write("opencv_face_model.yml")
    
    # Save known names
    with open("known_names.json", 'w') as f:
        json.dump(known_names, f)
    
    print("✓ Model trained and saved successfully!")
    print(f"📊 Training Summary:")
    print(f"   - Total face samples: {len(faces)}")
    print(f"   - Number of people: {len(known_names)}")
    print(f"   - People: {', '.join(known_names)}")
    
    # Step 7: Test the model
    print("\n🧪 Testing the model...")
    test_recognition(face_recognizer, known_names, face_cascade)

def test_recognition(face_recognizer, known_names, face_cascade):
    """Test the recognition system"""
    print("🎥 Testing recognition... Press 'q' to quit")
    print("📊 Confidence threshold: 100")
    print(f"👥 Known people: {', '.join(known_names)}")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))
            face_roi = cv2.equalizeHist(face_roi)
            
            # Predict
            label, confidence = face_recognizer.predict(face_roi)
            
            # Determine name and color based on confidence
            if confidence < 100:  # Higher threshold to be more lenient
                name = known_names[label] if label < len(known_names) else "Unknown"
                color = (0, 255, 0)  # Green for known face
                confidence_text = f"High ({confidence:.1f})"
            else:
                name = "Unknown"
                color = (0, 0, 255)  # Red for unknown face
                confidence_text = f"Low ({confidence:.1f})"
            
            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y-60), (x+w, y), color, cv2.FILLED)
            cv2.putText(frame, name, (x+6, y-40), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"Conf: {confidence:.1f}", (x+6, y-20), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(frame, "RECOGNIZED" if name != "Unknown" else "UNKNOWN", (x+6, y-5), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.4, (255, 255, 255), 1)
        
        # Display info
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Fixed Recognition Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    fix_recognition_system()
