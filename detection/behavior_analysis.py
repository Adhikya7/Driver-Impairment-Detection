def analyze_behavior(emotion):
    """
    Abnormal behavior includes:
    - Drowsiness (eye-based)
    - Strong negative emotions
    """

    if emotion in ["Drowsy", "Angry", "Sad", "Fear"]:
        return "ABNORMAL"
    return "NORMAL"
