# 🤖 Facial Recognition System

A real-time facial recognition system using your laptop's webcam with supervised learning capabilities. This project uses OpenCV for webcam access, face_recognition library for face detection and encoding, and scikit-learn for the machine learning model.

## 🚀 Features

- **Real-time face recognition** using your laptop's webcam
- **Supervised learning** with SVM classifier
- **Training data capture** - easily add new people to the system
- **Model persistence** - saves and loads trained models
- **Interactive menu** for easy navigation
- **Multiple face detection** in a single frame

## 📋 Requirements

- Python 3.7 or higher
- Webcam
- Windows 10/11 (tested on Windows)

## 🛠️ Installation

1. **Clone or download this project**

2. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

   **Note:** If you encounter issues installing `dlib` on Windows, you may need to install Visual Studio Build Tools first. Alternatively, you can try:
   ```bash
   pip install dlib-binary
   ```

3. **Verify installation:**
   ```bash
   python facial_recognition_project.py
   ```

## 🎯 Usage

### Quick Start

1. **Run the application:**
   ```bash
   python facial_recognition_project.py
   ```

2. **Follow the interactive menu:**
   - **Option 1:** Add new person to training data
   - **Option 2:** Train/Retrain the model
   - **Option 3:** Start real-time recognition
   - **Option 4:** View training data
   - **Option 5:** Exit

### Step-by-Step Workflow

1. **Add Training Data (Option 1):**
   - Enter the person's name
   - The webcam will open
   - Press 's' to capture a frame, 'q' to quit
   - Capture 20 different images for best results
   - Vary lighting, angles, and expressions

2. **Train the Model (Option 2):**
   - The system will process all training images
   - Extract face encodings using deep learning
   - Train an SVM classifier
   - Save the model for future use

3. **Real-time Recognition (Option 3):**
   - Start the webcam
   - Faces will be detected and labeled in real-time
   - Known faces show in green, unknown in red
   - Press 'q' to quit

## 📁 Project Structure

```
YorkUParkingSystem/
├── facial_recognition_project.py    # Main application
├── requirements.txt                 # Python dependencies
├── README.md                       # This file
├── training_data/                  # Training images (created automatically)
│   ├── person1/
│   ├── person2/
│   └── ...
├── facial_recognition_model.pkl    # Trained model (created after training)
└── face_encodings.json            # Face encodings (created after training)
```

## 🔧 Technical Details

### Machine Learning Pipeline

1. **Face Detection:** Uses `face_recognition` library (based on dlib)
2. **Feature Extraction:** 128-dimensional face encodings
3. **Classification:** Support Vector Machine (SVM) with linear kernel
4. **Supervised Learning:** Requires labeled training data

### Key Components

- **`FacialRecognitionSystem`:** Main class handling all functionality
- **`capture_training_data()`:** Webcam-based data collection
- **`train_model()`:** SVM training with face encodings
- **`recognize_faces_realtime()`:** Real-time recognition pipeline

## 🎨 Customization

### Adjusting Recognition Sensitivity

In `recognize_faces_realtime()`, modify the tolerance parameter:
```python
matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=0.6)
```
- Lower values (0.4-0.5): More strict matching
- Higher values (0.6-0.7): More lenient matching

### Changing Training Sample Count

In `capture_training_data()`, modify the default parameter:
```python
def capture_training_data(self, person_name, num_samples=20):
```

### Model Parameters

In `train_model()`, you can modify the SVM parameters:
```python
self.face_classifier = SVC(kernel='linear', probability=True)
```

## 🐛 Troubleshooting

### Common Issues

1. **"Could not open webcam"**
   - Ensure your webcam is not being used by another application
   - Try restarting your computer
   - Check device manager for webcam issues

2. **"Missing required library"**
   - Run `pip install -r requirements.txt`
   - For dlib issues on Windows, try `pip install dlib-binary`

3. **Poor recognition accuracy**
   - Capture more training images (20-30 per person)
   - Vary lighting conditions during training
   - Include different facial expressions
   - Adjust tolerance parameter

4. **Slow performance**
   - The system processes frames at 1/4 resolution for speed
   - Close other applications to free up resources
   - Consider reducing frame processing frequency

### Performance Tips

- **Good lighting** improves recognition accuracy
- **Multiple training angles** help with recognition
- **Regular model retraining** with new data improves performance
- **Clean training data** - remove blurry or poor quality images

## 🔒 Privacy & Security

- All training data is stored locally on your computer
- No data is sent to external servers
- You can delete training data at any time
- The system only processes images when actively running

## 📚 Learning Resources

- [OpenCV Documentation](https://docs.opencv.org/)
- [face_recognition Library](https://github.com/ageitgey/face_recognition)
- [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html)
- [dlib Face Recognition](http://dlib.net/face_recognition.py.html)

## 🤝 Contributing

Feel free to improve this project by:
- Adding new features
- Optimizing performance
- Improving the UI
- Adding more machine learning algorithms

## 📄 License

This project is open source and available under the MIT License.

---

**Happy Face Recognition! 🎉**
