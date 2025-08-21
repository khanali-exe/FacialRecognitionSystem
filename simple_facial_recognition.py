import cv2
import numpy as np
import os
import json
from datetime import datetime

class SimpleFacialRecognition:
    def __init__(self):
        self.known_names = []
        self.face_cascade = None
        self.face_recognizer = None
        self.training_data_path = "training_data/"
        self.model_path = "simple_face_model.yml"
        
        # Create directories if they don't exist
        os.makedirs(self.training_data_path, exist_ok=True)
        
        # Load face detection cascade
        self.load_face_cascade()
        
        # Initialize face recognizer with simple parameters
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        # Load existing model if available
        self.load_model()
        
    def load_face_cascade(self):
        """Load the face detection cascade classifier"""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            
            if not self.face_cascade.empty():
                print("✓ Face detection cascade loaded successfully")
            else:
                print("✗ Could not load face detection cascade")
                
        except Exception as e:
            print(f"✗ Error loading face cascade: {e}")
    
    def load_model(self):
        """Load existing trained model"""
        try:
            if os.path.exists(self.model_path):
                self.face_recognizer.read(self.model_path)
                print("✓ Loaded existing face recognition model")
                
                # Load known names from JSON
                names_path = "simple_known_names.json"
                if os.path.exists(names_path):
                    with open(names_path, 'r') as f:
                        self.known_names = json.load(f)
                    print(f"✓ Loaded {len(self.known_names)} known names")
                    
        except Exception as e:
            print(f"⚠ No existing model found or error loading: {e}")
    
    def save_model(self):
        """Save the trained model and known names"""
        try:
            self.face_recognizer.write(self.model_path)
            
            # Save known names
            with open("simple_known_names.json", 'w') as f:
                json.dump(self.known_names, f)
                
            print("✓ Model and names saved successfully")
        except Exception as e:
            print(f"✗ Error saving model: {e}")
    
    def capture_training_data(self, person_name, num_samples=20, camera_index=0):
        """Capture training data for a new person"""
        print(f"\n📸 Capturing training data for {person_name}")
        print(f"Using camera index: {camera_index}")
        print("Press 's' to capture, 'q' to quit")
        
        cap = cv2.VideoCapture(camera_index)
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
            
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # Draw rectangle around detected faces
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Display frame with instructions
            cv2.putText(frame, f"Capturing: {samples_captured}/{num_samples}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press 's' to capture, 'q' to quit", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Training Data Capture', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save the frame if face is detected
                if len(faces) > 0:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = os.path.join(person_dir, f"{person_name}_{timestamp}_{samples_captured}.jpg")
                    cv2.imwrite(filename, frame)
                    samples_captured += 1
                    print(f"✓ Captured sample {samples_captured}/{num_samples}")
                else:
                    print("⚠ No face detected in frame. Please position your face in the camera.")
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"✓ Captured {samples_captured} samples for {person_name}")
        return True
    
    def prepare_training_data(self):
        """Prepare training data from captured images"""
        print("\n🤖 Preparing training data...")
        
        faces = []
        labels = []
        label_id = 0
        self.known_names = []
        
        for person_name in os.listdir(self.training_data_path):
            person_dir = os.path.join(self.training_data_path, person_name)
            if os.path.isdir(person_dir):
                print(f"Processing {person_name}...")
                self.known_names.append(person_name)
                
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
                    detected_faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
                    
                    for (x, y, w, h) in detected_faces:
                        face_roi = gray[y:y+h, x:x+w]
                        # Resize to standard size
                        face_roi = cv2.resize(face_roi, (100, 100))
                        faces.append(face_roi)
                        labels.append(label_id)
                
                label_id += 1
        
        if not faces:
            print("✗ No training data found!")
            return False
        
        print(f"✓ Found {len(faces)} face samples from {len(self.known_names)} people")
        return faces, labels
    
    def train_model(self):
        """Train the facial recognition model"""
        print("\n🤖 Training facial recognition model...")
        
        # Prepare training data
        result = self.prepare_training_data()
        if not result:
            return False
        
        faces, labels = result
        
        # Convert to numpy arrays with proper data type
        faces = np.array(faces, dtype=np.uint8)
        labels = np.array(labels, dtype=np.int32)
        
        # Train the model
        self.face_recognizer.train(faces, labels)
        
        # Save the model
        self.save_model()
        
        print("✓ Model trained successfully!")
        print(f"📊 Training Summary:")
        print(f"   - Total face samples: {len(faces)}")
        print(f"   - Number of people: {len(self.known_names)}")
        print(f"   - People: {', '.join(self.known_names)}")
        return True
    
    def recognize_faces_realtime(self, camera_index=0):
        """Real-time face recognition using webcam"""
        if not self.known_names:
            print("⚠ No trained model found. Please train the model first.")
            return
        
        print("\n👁️ Starting real-time face recognition...")
        print(f"Using camera index: {camera_index}")
        print("Press 'q' to quit")
        print(f"📊 Recognized people: {', '.join(self.known_names)}")
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("✗ Error: Could not open webcam")
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("✗ Error reading from webcam")
                break
            
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            for (x, y, w, h) in faces:
                # Extract face ROI
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (100, 100))
                
                # Predict
                label, confidence = self.face_recognizer.predict(face_roi)
                
                # Determine name and color
                if confidence < 100:  # Lower confidence is better
                    name = self.known_names[label] if label < len(self.known_names) else "Unknown"
                    color = (0, 255, 0)  # Green for known face
                else:
                    name = "Unknown"
                    color = (0, 0, 255)  # Red for unknown face
                
                # Draw rectangle and label
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(frame, (x, y-35), (x+w, y), color, cv2.FILLED)
                cv2.putText(frame, f"{name} ({confidence:.1f})", (x+6, y-6), 
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow('Simple Facial Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def run_interactive_menu(self):
        """Run the interactive menu"""
        camera_index = 0  # Default camera
        
        while True:
            print("\n" + "="*50)
            print("🤖 SIMPLE FACIAL RECOGNITION SYSTEM")
            print("="*50)
            print("1. Add new person to training data")
            print("2. Train/Retrain model")
            print("3. Start real-time recognition")
            print("4. View training data")
            print("5. Change camera")
            print("6. Exit")
            print("-"*50)
            print(f"📹 Current camera: {camera_index}")
            
            choice = input("Enter your choice (1-6): ").strip()
            
            if choice == '1':
                person_name = input("Enter person's name: ").strip()
                if person_name:
                    self.capture_training_data(person_name, camera_index=camera_index)
            
            elif choice == '2':
                self.train_model()
            
            elif choice == '3':
                self.recognize_faces_realtime(camera_index=camera_index)
            
            elif choice == '4':
                self.view_training_data()
            
            elif choice == '5':
                try:
                    new_camera = int(input("Enter camera index (0, 1, 2, etc.): "))
                    camera_index = new_camera
                    print(f"✓ Camera changed to index {camera_index}")
                except ValueError:
                    print("❌ Invalid camera index. Please enter a number.")
            
            elif choice == '6':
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
        
        total_images = 0
        for person_name in os.listdir(self.training_data_path):
            person_dir = os.path.join(self.training_data_path, person_name)
            if os.path.isdir(person_dir):
                image_count = len([f for f in os.listdir(person_dir) 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                total_images += image_count
                print(f"👤 {person_name}: {image_count} images")
        
        print(f"\n📈 Total images: {total_images}")
        
        if self.known_names:
            print(f"\n🤖 Model Status: Trained")
            print(f"📈 Known faces: {len(self.known_names)}")
            print(f"👥 People: {', '.join(self.known_names)}")
        else:
            print(f"\n🤖 Model Status: Not trained")

if __name__ == "__main__":
    print("🚀 Initializing Simple Facial Recognition System...")
    
    # Check if required libraries are available
    try:
        import cv2
        print("✓ OpenCV is available")
    except ImportError as e:
        print(f"✗ Missing OpenCV: {e}")
        print("Please install OpenCV:")
        print("pip install opencv-python opencv-contrib-python")
        exit(1)
    
    # Initialize and run the system
    facial_system = SimpleFacialRecognition()
    facial_system.run_interactive_menu()
