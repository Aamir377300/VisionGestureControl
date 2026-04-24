# VisionGestureControl

<p align="center">
  <img src="assets/hero.png" alt="VisionGestureControl Hero" width="600">
</p>

A professional computer vision application that enables seamless web navigation using hand gestures. Control your browser—scroll through reels, articles, or feeds—without ever touching your mouse or keyboard.

Built with **MediaPipe's** state-of-the-art hand landmark detection, it tracks your palm position in real-time and translates vertical movement into precise scroll actions.

---

## ✨ Features

- **Real-time Tracking**: Sub-millisecond hand landmark detection via MediaPipe.
- **Natural Interaction**: Scroll up or down by simply moving your hand in the air.
- **Smart Cooldown**: Intelligent logic to prevent rapid-fire or accidental scrolling.
- **Visual Feedback**: On-screen indicators for landmarks, palm center, and detected gestures.
- **Cross-Platform**: Works on macOS, Windows, and Linux.

---

## 🛠 Tech Stack

- **[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)** — Real-time hand landmark detection.
- **[OpenCV](https://opencv.org/)** — High-performance webcam capture and frame processing.
- **[PyAutoGUI](https://pyautogui.readthedocs.io/)** — Cross-platform GUI automation for scrolling.
- **[Pytest](https://docs.pytest.org/)** — Robust testing suite with mocked hardware.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- A functional webcam
- OS: macOS, Windows, or Linux

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/VisionGestureControl.git
   cd VisionGestureControl
   ```

2. **Set up a Virtual Environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # macOS / Linux
   # OR
   venv\Scripts\activate         # Windows
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the AI Model**
   ```bash
   curl -L -o hand_landmarker.task \
     https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
   ```

---

## 🎮 Usage

Run the controller with:

```bash
python3 main.py
```

1. **Wait for the window**: A webcam feed will appear showing your hand landmarks.
2. **Navigate**: Open any scrollable page (Instagram, Twitter, News).
3. **Gesture**:
   - Move hand **UP** to scroll up.
   - Move hand **DOWN** to scroll down.
4. **Quit**: Press `q` while the webcam window is focused.

> [!IMPORTANT]
> **macOS Users:** If scrolling doesn't fire, you must grant your Terminal/IDE Accessibility permissions under:
> **System Settings → Privacy & Security → Accessibility**

---

## 🧪 Testing

We use `pytest` for unit testing. No webcam is required for tests as they use mocks for hardware interactions.

```bash
python3 -m pytest test_main.py -v
```

**Test Coverage:**
- Palm center geometry calculation.
- Gesture detection logic (thresholds and deltas).
- Action cooldown state management.
- Robust handling of invalid/empty frames.

---

## 🔍 How It Works

1. **Inference**: Each frame is processed by MediaPipe `HandLandmarker` to extract 21 3D hand landmarks.
2. **Centroid Tracking**: We calculate the palm's center using a weighted average of 6 key points (wrist and knuckle bases).
3. **Delta Analysis**: The system compares the current Y-position with the previous frame's Y-position.
4. **Thresholding**: A scroll event is triggered only if the movement exceeds **5% of the frame height**.
5. **Automation**: `PyAutoGUI` executes the native scroll command based on the detected direction.

---