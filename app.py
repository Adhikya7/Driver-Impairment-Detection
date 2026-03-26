import cv2
import streamlit as st
import tempfile
import numpy as np
import time

# Import local modules
from detection.face_detection import detect_face_and_eyes
from detection.emotion_recognition import predict_emotion

# -----------------------------
# 1. Setup & Session State
# -----------------------------
st.set_page_config(page_title="SafeDrive AI", layout="wide")
st.markdown("""<style>.stAlert { padding: 10px; border-radius: 5px; }</style>""", unsafe_allow_html=True)
st.title("🚗 AI-Powered Driver Safety System")

if 'video_state' not in st.session_state: st.session_state['video_state'] = "stopped"
if 'last_status' not in st.session_state: st.session_state['last_status'] = "SAFE"
if 'last_action' not in st.session_state: st.session_state['last_action'] = "NORMAL DRIVING"

# -----------------------------
# 2. Controls & Sidebar
# -----------------------------
st.sidebar.header("Control Panel")
input_source = st.sidebar.radio("Select Input Source", ["Video File", "Webcam"])

video_file = None
if input_source == "Video File":
    # The file uploader provides a buffer, not a file path
    video_file = st.sidebar.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

sensitivity = st.sidebar.slider("Drowsiness Sensitivity", 15, 60, 40)

def on_play(): st.session_state['video_state'] = "playing"
def on_stop(): st.session_state['video_state'] = "stopped"

c1, c2 = st.sidebar.columns(2)
with c1: st.button("▶ Play", on_click=on_play, use_container_width=True)
with c2: st.button("⏹ Stop", on_click=on_stop, use_container_width=True)

# -----------------------------
# 3. UI Layout
# -----------------------------
col1, col2 = st.columns([0.7, 0.3])
frame_placeholder = col1.empty()
status_box = col2.empty()
action_box = col2.empty()
metric_emotion = col2.empty()

# -----------------------------
# 4. Processing Loop
# -----------------------------
if st.session_state['video_state'] == "playing":
    cap = None
    target_fps = 30 # Default

    # HANDLING VIDEO UPLOAD: Crucial Fix
    if input_source == "Video File" and video_file:
        # Save the uploaded buffer to a temporary file on disk
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(video_file.read())
        cap = cv2.VideoCapture(tfile.name)
        target_fps = cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
    
    elif input_source == "Webcam":
        cap = cv2.VideoCapture(0)

    if cap:
        missing_face_counter = 0
        # Increased threshold (120 frames) to handle mask-related detection gaps
        MAX_MISSING = 120 

        while cap.isOpened() and st.session_state['video_state'] == "playing":
            start_time = time.time()
            ret, frame = cap.read()
            if not ret: break

            # Optimization: Resize for faster runtime
            frame_resized = cv2.resize(frame, (640, 480))
            
            # 1. DETECT
            face_roi, coords, eyes, eyes_missing, det_type = detect_face_and_eyes(frame_resized)
            
            # 2. LOGIC
            status = "SAFE"
            alert = "success"
            action = "NORMAL DRIVING"
            emotion = "Neutral"

            if face_roi is not None:
                missing_face_counter = 0
                emotion = predict_emotion(face_roi)
                # Drawing bounding box
                cv2.rectangle(frame_resized, (coords[0], coords[1]), (coords[0]+coords[2], coords[1]+coords[3]), (0, 255, 0), 2)
                if eyes_missing:
                    status, alert, action = "IMPAIRED (DROWSY)", "error", "⚠️ PULL OVER"
            else:
                missing_face_counter += 1
                # Only trigger alert if face is missing for a significant time
                if missing_face_counter > MAX_MISSING:
                    status, alert, action = "CRITICAL: DRIVER SLUMPED", "error", "🛑 EMERGENCY STOP"
                else:
                    status = "SAFE (TRACKING)"

            # 3. UPDATE DASHBOARD (ENLARGED FONT CHANGES HERE)
            frame_placeholder.image(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB))
            if alert == "error": status_box.error(f"### STATUS: {status}")
            else: status_box.success(f"### STATUS: {status}")
            
            # Enlarged Action and Emotion using Markdown HTML
            action_box.markdown(f"### Action: {action}")
            metric_emotion.markdown(f"### Emotion: \n ## {emotion}")

            # 4. FPS CONTROL: Fixes "Fast Forward" issue
            processing_time = time.time() - start_time
            sleep_time = (1.0 / target_fps) - processing_time
            if sleep_time > 0:
                time.sleep(sleep_time)

        cap.release()