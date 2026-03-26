import cv2
import os

# Load Paths
frontal_path = cv2.data.haarcascades + "haarcascade_frontalface_alt.xml"
profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
eye_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"

# Fallback
if not os.path.exists(frontal_path):
    frontal_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
if not os.path.exists(eye_path):
    eye_path = cv2.data.haarcascades + "haarcascade_eye.xml"

# Initialize
face_cascade = cv2.CascadeClassifier(frontal_path)
profile_cascade = cv2.CascadeClassifier(profile_path)
eye_cascade = cv2.CascadeClassifier(eye_path)

def detect_face_and_eyes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray) # Improves detection in shadow

    # 1. Frontal Face
    faces_frontal = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(100, 100)
    )

    face_roi = None
    face_coords = None
    eyes = []
    eyes_missing = False
    detection_type = "None"

    if len(faces_frontal) > 0:
        # Largest face
        x, y, w, h = max(faces_frontal, key=lambda f: f[2] * f[3])
        face_roi = frame[y:y+h, x:x+w]
        face_coords = (x, y, w, h)
        detection_type = "Frontal"
        
        # Eyes
        face_gray = gray[y:y+h, x:x+w]
        eyes_raw = eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        
        if len(eyes_raw) > 2:
            eyes = sorted(eyes_raw, key=lambda e: e[2]*e[3], reverse=True)[:2]
        else:
            eyes = eyes_raw
        eyes_missing = len(eyes) == 0

    # 2. Profile Face (Side View)
    else:
        # Try finding a profile face (looking left or right)
        faces_profile = profile_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(100, 100)
        )
        
        if len(faces_profile) > 0:
            x, y, w, h = max(faces_profile, key=lambda f: f[2] * f[3])
            face_roi = frame[y:y+h, x:x+w]
            face_coords = (x, y, w, h)
            detection_type = "Profile"
            eyes_missing = False 
            
            # NOTE: If we see a profile, we assume the eyes are OPEN/BUSY, not sleeping.
            
    return face_roi, face_coords, eyes, eyes_missing, detection_type