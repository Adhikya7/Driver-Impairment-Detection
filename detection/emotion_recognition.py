import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model once when the module is imported
# Compile=False is safer for inference to avoid version mismatches
emotion_model = load_model("models/emotion_model.h5", compile=False)

# Get the input shape required by the model (e.g., 48 or 64)
# model.input_shape returns something like (None, 48, 48, 1)
required_shape = emotion_model.input_shape[1:3] 

# Standard Emotion Labels
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

def predict_emotion(face_img):
    if face_img is None or face_img.size == 0:
        return "Neutral"

    try:
        # 1. Resize to match EXACTLY what the model expects
        face_resized = cv2.resize(face_img, required_shape)

        # 2. Convert to Grayscale
        # Most emotion models are trained on grayscale (Check your specific model if results are bad)
        if len(face_resized.shape) == 3:
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_resized

        # 3. Normalize (0-1 range)
        face_normalized = face_gray / 255.0

        # 4. Reshape for the model: (1, height, width, 1)
        face_input = np.reshape(face_normalized, (1, required_shape[0], required_shape[1], 1))

        # 5. Predict
        preds = emotion_model.predict(face_input, verbose=0)
        return EMOTIONS[np.argmax(preds)]
        
    except Exception as e:
        print(f"Prediction Error: {e}")
        return "Neutral"