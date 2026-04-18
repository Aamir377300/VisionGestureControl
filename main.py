import cv2
import mediapipe as mp
import pyautogui
import time
import os

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)

# Landmark indices that form the palm center
PALM_POINTS = [0, 1, 5, 9, 13, 17]

# Path to the hand landmarker model (same directory as this script)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


class GestureController:
    def __init__(self):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

        self.scroll_cooldown = 0.4  # seconds between scroll actions
        self.last_action_time = time.time()
        self.prev_hand_position = None

        # Gesture threshold (fraction of frame height)
        self.scroll_threshold = 0.05

    def _draw_landmarks(self, frame, hand_landmarks_list):
        """Draw hand landmarks and connections on the frame."""
        h, w = frame.shape[:2]
        for hand_landmarks in hand_landmarks_list:
            # Draw each landmark point
            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

            # Draw connections
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
                (0, 5), (5, 6), (6, 7), (7, 8),        # index
                (0, 9), (9, 10), (10, 11), (11, 12),   # middle
                (0, 13), (13, 14), (14, 15), (15, 16), # ring
                (0, 17), (17, 18), (18, 19), (19, 20), # pinky
                (5, 9), (9, 13), (13, 17),              # palm
            ]
            for start, end in connections:
                x1, y1 = int(hand_landmarks[start].x * w), int(hand_landmarks[start].y * h)
                x2, y2 = int(hand_landmarks[end].x * w), int(hand_landmarks[end].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 200), 1)

    def calculate_palm_center(self, hand_landmarks, frame_width, frame_height):
        """Calculate the center of the palm based on hand landmarks."""
        x_sum = sum(hand_landmarks[p].x for p in PALM_POINTS)
        y_sum = sum(hand_landmarks[p].y for p in PALM_POINTS)
        return [
            (x_sum * frame_width) / len(PALM_POINTS),
            (y_sum * frame_height) / len(PALM_POINTS),
        ]

    def detect_gestures(self, frame):
        """Process a BGR frame, detect hand gestures, and return annotated frame + gesture."""
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Wrap in MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.landmarker.detect(mp_image)

        gesture = "none"

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]

            self._draw_landmarks(frame, result.hand_landmarks)

            palm_center = self.calculate_palm_center(hand_landmarks, w, h)

            if self.prev_hand_position is not None:
                vertical_movement = palm_center[1] - self.prev_hand_position[1]

                current_time = time.time()
                if current_time - self.last_action_time > self.scroll_cooldown:
                    if vertical_movement > self.scroll_threshold * h:
                        gesture = "scroll_down"
                        self.last_action_time = current_time
                    elif vertical_movement < -self.scroll_threshold * h:
                        gesture = "scroll_up"
                        self.last_action_time = current_time

                cv2.putText(
                    frame,
                    f"V-Move: {vertical_movement:.2f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_PLAIN,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            self.prev_hand_position = palm_center

            # Draw palm center dot
            cv2.circle(frame, (int(palm_center[0]), int(palm_center[1])), 10, (0, 255, 0), -1)
        else:
            self.prev_hand_position = None

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (10, 30),
            cv2.FONT_HERSHEY_PLAIN,
            0.7,
            (0, 0, 255),
            2,
        )

        return frame, gesture

    def execute_action(self, gesture):
        """Execute the action corresponding to the detected gesture."""
        if gesture == "scroll_down":
            pyautogui.scroll(-100)
            print("Scrolling down")
        elif gesture == "scroll_up":
            pyautogui.scroll(100)
            print("Scrolling up")

    def close(self):
        self.landmarker.close()


def main():
    controller = GestureController()
    cap = cv2.VideoCapture(0)

    print("=== Hand Gesture Social Media Controller ===")
    print("Hold your hand in front of the camera")
    print("Move your hand up/down to scroll")
    print("Press 'q' to quit")

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to capture video")
                break

            if frame is None or frame.shape[0] == 0 or frame.shape[1] == 0:
                print("Invalid video frame received")
                continue

            frame = cv2.flip(frame, 1)
            frame, gesture = controller.detect_gestures(frame)
            controller.execute_action(gesture)

            cv2.imshow("Hand Gesture Controller", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        controller.close()


if __name__ == "__main__":
    main()
