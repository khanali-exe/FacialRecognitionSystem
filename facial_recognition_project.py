import cv2
import numpy as np
import os
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import face_recognition
import json
from datetime import datetime
import threading
import time

class FacialRecognitionSystem:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.face_classifier = None
        self.label_encoder = LabelEncoder()
        self.model_path = "facial_recognition_model.pkl"
        self.encodings_path = "face_encodings.json"
        self.training_data_path = "training_data/"
        
        # Create directories if they don't exist
        os.makedirs(self.training_data_path, exist_ok=True)
        
        # Load existing model and encodings if available
        self.load_model()
        
    def load_model(self):
        """Load existing trained model and face encodings"""
        try:
            if os.path.exists(self.model_path):
                with open(self.model_path, 'rb') as f:
                    self.face_classifier = pickle.load(f)
                print("✓ Loaded existing model")
            
            if os.path.exists(self.encodings_path):
                with open(self.encodings_path, 'r') as f:
                    data = json.load(f)
                    self.known_face_encodings = [np.array(enc) for enc in data['encodings']]
                    self.known_face_names = data['names']
                print("✓ Loaded existing face encodings")
                
        except Exception as e:
            print(f"⚠ No existing model found or error loading: {e}")
    
    def save_model(self):
        """Save the trained model and face encodings"""
        try:
            with open(self.model_path, 'wb') as f:
                pickle.dump(self.face_classifier, f)
            
            # Save encodings as JSON (numpy arrays need to be converted to lists)
            encodings_list = [enc.tolist() for enc in self.known_face_encodings]
            data = {
                'encodings': encodings_list,
                'names': self.known_face_names
            }
            with open(self.encodings_path, 'w') as f:
                json.dump(data, f)
                
            print("✓ Model and encodings saved successfully")
        except Exception as e:
            print(f"✗ Error saving model: {e}")
    
    def capture_training_data(self, person_name, num_samples=20):
        """Capture training data for a new person"""
        print(f"\n📸 Capturing training data for {person_name}")
        print("Press 'q' to quit, 's' to skip current frame")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("✗ Error: Could not open webcam")
            return False
        
        samples_captured = 0
        person_dir = os.path.join(self.training_data_path, person_name)
        os.makedirs(person_dir, exist_ok=True)
        
        while samples_captured < num_samples:
            ret, frame = cap.read()
            if not ret:
                print("✗ Error reading from webcam")
                break
            
            # Display frame
            cv2.putText(frame, f"Capturing: {samples_captured}/{num_samples}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press 's' to capture, 'q' to quit", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow('Training Data Capture', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save the frame
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(person_dir, f"{person_name}_{timestamp}_{samples_captured}.jpg")
                cv2.imwrite(filename, frame)
                samples_captured += 1
                print(f"✓ Captured sample {samples_captured}/{num_samples}")
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"✓ Captured {samples_captured} samples for {person_name}")
        return True
    
    def extract_face_encodings(self, image_path):
        """Extract face encodings from an image"""
        try:
            image = face_recognition.load_image_file(image_path)
            face_encodings = face_recognition.face_encodings(image)
            return face_encodings
        except Exception as e:
            print(f"✗ Error extracting encodings from {image_path}: {e}")
            return []
    
    def train_model(self):
        """Train the facial recognition model using supervised learning"""
        print("\n🤖 Training facial recognition model...")
        
        # Collect all training data
        all_encodings = []
        all_names = []
        
        for person_name in os.listdir(self.training_data_path):
            person_dir = os.path.join(self.training_data_path, person_name)
            if os.path.isdir(person_dir):
                print(f"Processing {person_name}...")
                
                for image_file in os.listdir(person_dir):
                    if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_path = os.path.join(person_dir, image_file)
                        face_encodings = self.extract_face_encodings(image_path)
                        
                        for encoding in face_encodings:
                            all_encodings.append(encoding)
                            all_names.append(person_name)
        
        if not all_encodings:
            print("✗ No training data found!")
            return False
        
        print(f"✓ Found {len(all_encodings)} face encodings from {len(set(all_names))} people")
        
        # Convert to numpy arrays
        X = np.array(all_encodings)
        y = np.array(all_names)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Train SVM classifier
        self.face_classifier = SVC(kernel='linear', probability=True)
        self.face_classifier.fit(X, y_encoded)
        
        # Update known faces
        self.known_face_encodings = all_encodings
        self.known_face_names = all_names
        
        # Save the model
        self.save_model()
        
        print("✓ Model trained successfully!")
        return True
    
    def recognize_faces_realtime(self):
        """Real-time face recognition using webcam"""
        print("\n👁️ Starting real-time face recognition...")
        print("Press 'q' to quit")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("✗ Error: Could not open webcam")
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("✗ Error reading from webcam")
                break
            
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = small_frame[:, :, ::-1]
            
            # Find faces in the frame
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            face_names = []
            for face_encoding in face_encodings:
                # Compare with known faces
                matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=0.6)
                name = "Unknown"
                
                if True in matches:
                    first_match_index = matches.index(True)
                    name = self.known_face_names[first_match_index]
                
                face_names.append(name)
            
            # Draw results on frame
            for (top, right, bottom, left), name in zip(face_locations, face_names):
                # Scale back up face locations
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                # Draw rectangle around face
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                # Draw name label
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom - 6), 
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow('Facial Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def run_interactive_menu(self):
        """Run the interactive menu for the facial recognition system"""
        while True:
            print("\n" + "="*50)
            print("🤖 FACIAL RECOGNITION SYSTEM")
            print("="*50)
            print("1. Add new person to training data")
            print("2. Train/Retrain model")
            print("3. Start real-time recognition")
            print("4. View training data")
            print("5. Exit")
            print("-"*50)
            
            choice = input("Enter your choice (1-5): ").strip()
            
            if choice == '1':
                person_name = input("Enter person's name: ").strip()
                if person_name:
                    self.capture_training_data(person_name)
            
            elif choice == '2':
                self.train_model()
            
            elif choice == '3':
                if self.face_classifier is None:
                    print("⚠ No trained model found. Please train the model first (option 2).")
                else:
                    self.recognize_faces_realtime()
            
            elif choice == '4':
                self.view_training_data()
            
            elif choice == '5':
                print("👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please try again.")

    def view_training_data(self):
        """View current training data"""
        print("\n📊 TRAINING DATA SUMMARY")
        print("-"*30)
        
        if not os.path.exists(self.training_data_path):
            print("No training data directory found.")
            return
        
        for person_name in os.listdir(self.training_data_path):
            person_dir = os.path.join(self.training_data_path, person_name)
            if os.path.isdir(person_dir):
                image_count = len([f for f in os.listdir(person_dir) 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                print(f"👤 {person_name}: {image_count} images")
        
        if self.face_classifier is not None:
            print(f"\n🤖 Model Status: Trained")
            print(f"📈 Known faces: {len(set(self.known_face_names))}")
        else:
            print(f"\n🤖 Model Status: Not trained")

if __name__ == "__main__":
    print("🚀 Initializing Facial Recognition System...")
    
    # Check if required libraries are available
    try:
        import cv2
        import face_recognition
        import sklearn
        print("✓ All required libraries are available")
    except ImportError as e:
        print(f"✗ Missing required library: {e}")
        print("Please install required packages:")
        print("pip install opencv-python face-recognition scikit-learn numpy")
        exit(1)
    
    # Initialize and run the system
    facial_system = FacialRecognitionSystem()
    facial_system.run_interactive_menu()
