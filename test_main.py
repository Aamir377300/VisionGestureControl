import unittest
from unittest.mock import MagicMock, patch, PropertyMock
import sys
import types

# ---------------------------------------------------------------------------
# Mock heavy dependencies before importing main
# ---------------------------------------------------------------------------

# --- cv2 mock ---
cv2_mock = MagicMock()
sys.modules["cv2"] = cv2_mock

# --- pyautogui mock ---
sys.modules["pyautogui"] = MagicMock()

# --- mediapipe mock (tasks API) ---
mp_mock = MagicMock()

# mp.Image and mp.ImageFormat
mp_mock.Image = MagicMock()
mp_mock.ImageFormat.SRGB = 0

# mediapipe.tasks.python.BaseOptions
base_options_mock = MagicMock()
tasks_mock = types.ModuleType("mediapipe.tasks")
tasks_python_mock = types.ModuleType("mediapipe.tasks.python")
tasks_python_mock.BaseOptions = base_options_mock

# mediapipe.tasks.python.vision
vision_mock = types.ModuleType("mediapipe.tasks.python.vision")
hand_landmarker_mock = MagicMock()
hand_landmarker_mock.create_from_options.return_value = MagicMock()
vision_mock.HandLandmarker = hand_landmarker_mock
vision_mock.HandLandmarkerOptions = MagicMock()
vision_mock.RunningMode = MagicMock()

# mediapipe.tasks.python.vision.core.vision_task_running_mode
running_mode_mock = types.ModuleType(
    "mediapipe.tasks.python.vision.core.vision_task_running_mode"
)
running_mode_mock.VisionTaskRunningMode = MagicMock()

sys.modules["mediapipe"] = mp_mock
sys.modules["mediapipe.tasks"] = tasks_mock
sys.modules["mediapipe.tasks.python"] = tasks_python_mock
sys.modules["mediapipe.tasks.python.vision"] = vision_mock
sys.modules["mediapipe.tasks.python.vision.core"] = MagicMock()
sys.modules[
    "mediapipe.tasks.python.vision.core.vision_task_running_mode"
] = running_mode_mock

# Now safe to import
from main import GestureController  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_landmark(x, y):
    lm = MagicMock()
    lm.x = x
    lm.y = y
    return lm


def _make_hand_landmarks():
    """21 landmarks with x = i*0.1, y = i*0.2"""
    return [_make_landmark(i * 0.1, i * 0.2) for i in range(21)]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestCalculatePalmCenter(unittest.TestCase):
    def setUp(self):
        self.controller = GestureController()

    def test_known_values(self):
        """
        palm_points = [0, 1, 5, 9, 13, 17]
        x_sum = 0 + 0.1 + 0.5 + 0.9 + 1.3 + 1.7 = 4.5  → (4.5 * 100) / 6 = 75.0
        y_sum = 0 + 0.2 + 1.0 + 1.8 + 2.6 + 3.4 = 9.0  → (9.0 * 200) / 6 = 300.0
        """
        landmarks = _make_hand_landmarks()
        cx, cy = self.controller.calculate_palm_center(landmarks, 100, 200)
        self.assertAlmostEqual(cx, 75.0)
        self.assertAlmostEqual(cy, 300.0)

    def test_all_zero_landmarks(self):
        landmarks = [_make_landmark(0.0, 0.0) for _ in range(21)]
        cx, cy = self.controller.calculate_palm_center(landmarks, 640, 480)
        self.assertEqual(cx, 0.0)
        self.assertEqual(cy, 0.0)

    def test_all_one_landmarks(self):
        landmarks = [_make_landmark(1.0, 1.0) for _ in range(21)]
        cx, cy = self.controller.calculate_palm_center(landmarks, 640, 480)
        self.assertAlmostEqual(cx, 640.0)
        self.assertAlmostEqual(cy, 480.0)


class TestExecuteAction(unittest.TestCase):
    def setUp(self):
        self.controller = GestureController()

    def test_scroll_down(self):
        import pyautogui
        self.controller.execute_action("scroll_down")
        pyautogui.scroll.assert_called_with(-100)

    def test_scroll_up(self):
        import pyautogui
        self.controller.execute_action("scroll_up")
        pyautogui.scroll.assert_called_with(100)

    def test_no_action_on_none(self):
        import pyautogui
        pyautogui.scroll.reset_mock()
        self.controller.execute_action("none")
        pyautogui.scroll.assert_not_called()


class TestGestureDetection(unittest.TestCase):
    def setUp(self):
        self.controller = GestureController()

    def test_no_hand_resets_prev_position(self):
        """When no hand is detected, prev_hand_position should be cleared."""
        self.controller.prev_hand_position = [100, 100]

        # Simulate detect result with no hand landmarks
        mock_result = MagicMock()
        mock_result.hand_landmarks = []
        self.controller.landmarker.detect.return_value = mock_result

        import numpy as np
        frame = MagicMock()
        frame.shape = (480, 640, 3)
        cv2_mock.cvtColor.return_value = frame

        self.controller.detect_gestures(frame)
        self.assertIsNone(self.controller.prev_hand_position)

    def test_scroll_down_detected(self):
        """A downward hand movement beyond threshold should produce scroll_down."""
        self.controller.prev_hand_position = [320, 100]  # hand was high up
        self.controller.last_action_time = 0  # cooldown already passed

        landmarks = _make_hand_landmarks()
        # Move palm center far down: palm y points [0,1,5,9,13,17] all at y=1.0
        for i in [0, 1, 5, 9, 13, 17]:
            landmarks[i].y = 1.0  # bottom of frame → cy = 480

        mock_result = MagicMock()
        mock_result.hand_landmarks = [landmarks]
        self.controller.landmarker.detect.return_value = mock_result

        frame = MagicMock()
        frame.shape = (480, 640, 3)
        cv2_mock.cvtColor.return_value = frame

        _, gesture = self.controller.detect_gestures(frame)
        self.assertEqual(gesture, "scroll_down")

    def test_scroll_up_detected(self):
        """An upward hand movement beyond threshold should produce scroll_up."""
        self.controller.prev_hand_position = [320, 400]  # hand was low
        self.controller.last_action_time = 0

        landmarks = _make_hand_landmarks()
        for i in [0, 1, 5, 9, 13, 17]:
            landmarks[i].y = 0.0  # top of frame → cy = 0

        mock_result = MagicMock()
        mock_result.hand_landmarks = [landmarks]
        self.controller.landmarker.detect.return_value = mock_result

        frame = MagicMock()
        frame.shape = (480, 640, 3)
        cv2_mock.cvtColor.return_value = frame

        _, gesture = self.controller.detect_gestures(frame)
        self.assertEqual(gesture, "scroll_up")

    def test_cooldown_prevents_rapid_scroll(self):
        """Gesture within cooldown window should return 'none'."""
        import time
        self.controller.prev_hand_position = [320, 100]
        self.controller.last_action_time = time.time()  # just triggered

        landmarks = _make_hand_landmarks()
        for i in [0, 1, 5, 9, 13, 17]:
            landmarks[i].y = 1.0

        mock_result = MagicMock()
        mock_result.hand_landmarks = [landmarks]
        self.controller.landmarker.detect.return_value = mock_result

        frame = MagicMock()
        frame.shape = (480, 640, 3)
        cv2_mock.cvtColor.return_value = frame

        _, gesture = self.controller.detect_gestures(frame)
        self.assertEqual(gesture, "none")


class TestMainInvalidFrame(unittest.TestCase):
    @patch("main.cv2")
    def test_invalid_frame_skipped(self, mock_cv2):
        from main import main

        mock_cap = MagicMock()
        mock_cv2.VideoCapture.return_value = mock_cap
        mock_cap.isOpened.side_effect = [True, False]

        mock_frame = MagicMock()
        mock_frame.shape = (0, 0, 3)
        mock_cap.read.return_value = (True, mock_frame)

        try:
            main()
        except Exception as e:
            self.fail(f"main() raised {type(e).__name__} unexpectedly: {e}")

        mock_cv2.flip.assert_not_called()


if __name__ == "__main__":
    unittest.main()
