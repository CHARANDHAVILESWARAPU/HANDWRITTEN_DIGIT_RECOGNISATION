import cv2
import urllib.request
import os
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from typing import Tuple, List, Dict, Optional

class HandTracker:
    def __init__(self, max_num_hands: int = 1, min_detection_confidence: float = 0.60, min_tracking_confidence: float = 0.60):
        self.model_path = "hand_landmarker.task"
        if not os.path.exists(self.model_path):
            print("[INFO] Downloading MediaPipe model...")
            urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", self.model_path)
            
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None

        self.connections = [
            (0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8),
            (5,9), (9,10), (10,11), (11,12), (9,13), (13,14), (14,15), (15,16),
            (13,17), (17,18), (18,19), (19,20), (0,17)
        ]

    def find_hands(self, frame: cv2.Mat, draw: bool = True) -> cv2.Mat:
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        timestamp_ms = int(time.time() * 1000)
        self.results = self.detector.detect_for_video(mp_image, timestamp_ms)

        if self.results.hand_landmarks and draw:
            for hand_landmarks in self.results.hand_landmarks:
                h, w, _ = frame.shape
                for conn in self.connections:
                    x1, y1 = int(hand_landmarks[conn[0]].x * w), int(hand_landmarks[conn[0]].y * h)
                    x2, y2 = int(hand_landmarks[conn[1]].x * w), int(hand_landmarks[conn[1]].y * h)
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 180), 2)
        return frame

    def get_landmarks(self, frame: cv2.Mat) -> List[Tuple[int, int]]:
        landmarks = []
        if self.results and self.results.hand_landmarks:
            h, w, _ = frame.shape
            for lm in self.results.hand_landmarks[0]:
                landmarks.append((int(lm.x * w), int(lm.y * h)))
        return landmarks

    def get_finger_states(self, landmarks: List[Tuple[int, int]]) -> Dict[str, bool]:
        if not landmarks or len(landmarks) < 21:
            return {"index_up": False, "middle_up": False, "thumb_open": False, "draw_mode": False}

        # Simplified logic: If the tip is significantly above the lower joint, it's UP.
        index_up = landmarks[8][1] < landmarks[6][1]
        middle_up = landmarks[12][1] < landmarks[10][1]
        
        # Check if thumb is extended far away from the index finger base
        thumb_dist = abs(landmarks[4][0] - landmarks[5][0])
        thumb_open = thumb_dist > 80

        return {
            "index_up": index_up,
            "middle_up": middle_up,
            "thumb_open": thumb_open and not index_up and not middle_up, 
            "draw_mode": index_up and not middle_up
        }

    def get_index_tip(self, landmarks: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        return landmarks[8] if landmarks and len(landmarks) >= 9 else None