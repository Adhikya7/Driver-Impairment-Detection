# AI-Based Driver Impairment Detection and Smart Vehicle Safety System

### SafeDrive AI – Intelligent Driver Monitoring System

## Overview

SafeDrive AI is an AI-based driver monitoring system designed to identify potential signs of driver impairment using computer vision and deep learning. The system analyses facial features, eye activity and emotional states to assess driver alertness and generate appropriate safety warnings.

The project provides a low-cost, camera-based approach without requiring additional physical sensors.

## Features

- Real-time driver monitoring using a webcam
- Uploaded video analysis
- Face and eye detection using Haar Cascade classifiers
- CNN-based emotion recognition
- Drowsiness detection
- Rule-based driver impairment assessment
- SAFE and IMPAIRED status classification
- Vehicle safety warning alerts
- Interactive Streamlit interface

## Technologies Used

- Python
- OpenCV
- TensorFlow
- Keras
- Convolutional Neural Networks (CNN)
- Haar Cascade Classifiers
- NumPy
- Streamlit

## Project Workflow

1. Capture video input through a webcam or uploaded video.
2. Detect the driver's face and eyes using OpenCV.
3. Analyse eye activity and facial expressions.
4. Predict emotional states using a trained CNN model.
5. Evaluate potential impairment using a rule-based decision engine.
6. Display the driver status and corresponding safety warning.

## System Architecture

```text
Webcam / Video Input
         |
         v
Face and Eye Detection
         |
         v
Drowsiness and Emotion Analysis
         |
         v
Rule-Based Decision Engine
         |
         v
Driver Status and Safety Alerts
```

## Project Structure

```text
Driver-Impairment-Detection/
├── detection/
├── models/
├── videos/
├── app.py
├── decision_engine.py
├── test_model.py
├── haarcascade_frontalface_default.xml
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Adhikya7/Driver-Impairment-Detection.git
cd Driver-Impairment-Detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

## Usage

1. Launch the Streamlit application.
2. Select a webcam or upload a video.
3. Start driver monitoring.
4. Observe the detected emotional state and driver status.
5. View the corresponding safety warnings.

## Research Publication

This project was developed as a final-year engineering project and presented at the ACME TECH-2K26 International Conference, with publication in the ISJEM Conference Proceedings.

## Disclaimer

This project is an academic prototype intended for educational and research purposes. It is not a certified driver safety system and does not directly control vehicle speed or braking.

## Author

**Payyavala Adhikya – Project Team Lead**

[GitHub Profile](https://github.com/Adhikya7)
