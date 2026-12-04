# 💪 Push-Up Counter

A real-time push-up counting application built with Python, OpenCV, and MediaPipe Pose Landmarker.

This project uses computer vision to detect body movements, calculate elbow angles, and automatically count push-up repetitions through a webcam.

## ✨ Features

- Real-time body pose detection
- Automatic push-up repetition counting
- Elbow angle calculation
- Live webcam processing
- Visual body landmark tracking
- Real-time FPS display
- Sound notification on repetition (Windows)
- Counter reset functionality

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe Pose Landmarker
- NumPy

## ⚙️ How It Works

1. Captures live video through a webcam.
2. Detects body landmarks using MediaPipe.
3. Calculates elbow angles using shoulder, elbow, and wrist positions.
4. Detects DOWN and UP movement states.
5. Counts a repetition when a complete push-up movement is detected.

## 📥 Installation

### 1. Clone the repository

```bash
git clone https://github.com/rasullaziz/pushup-counter-byrasul.git
```

### 2. Navigate to the project directory

```bash
cd pushup-counter-byrasul
```

### 3. Install dependencies

```bash
pip install opencv-python mediapipe numpy
```

### 4. Download the MediaPipe model

Download the `pose_landmarker_full.task` model and place it in your Desktop folder.

[Download Pose Landmarker Model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task)

### 5. Run the application

```bash
python pushup_counter.py
```

## 🎮 Controls

| Key | Action |
|:---:|---|
| `R` | Reset counter |
| `Q` | Quit application |
| `ESC` | Quit application |

## 🎯 Project Goal

The goal of this project is to explore computer vision, real-time image processing, and human pose estimation through a practical Python application.

## 👨‍💻 Author

**Rasul Aziz**

Computer Engineering Student

[GitHub Profile](https://github.com/rasullaziz)

---

⭐ If you find this project interesting, feel free to give it a star!
,
