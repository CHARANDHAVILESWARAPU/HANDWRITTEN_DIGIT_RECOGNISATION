import cv2
import numpy as np
from typing import Tuple, Deque

class VirtualCanvas:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def draw_point(self, x: int, y: int, prev_x: int, prev_y: int):
        cv2.line(self.canvas, (prev_x, prev_y), (x, y), (255, 255, 255), thickness=12)

    def clear(self):
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def has_content(self) -> bool:
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        return cv2.countNonZero(gray) > 0

    def get_digit_crop(self) -> np.ndarray:
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        coords = cv2.findNonZero(gray)
        if coords is None:
            return None
        x, y, w, h = cv2.boundingRect(coords)
        return gray[y:y+h, x:x+w]

    def get_overlay(self, frame: np.ndarray, alpha: float = 0.7) -> np.ndarray:
        colored_canvas = np.zeros_like(self.canvas)
        mask = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY) > 0
        colored_canvas[mask] = [0, 255, 170]
        return cv2.addWeighted(frame, 1.0, colored_canvas, alpha, 0)

    def draw_trail(self, frame: np.ndarray, points_deque: Deque[Tuple[int, int]], color: Tuple[int, int, int] = (0, 255, 180)):
        for i in range(1, len(points_deque)):
            if points_deque[i - 1] is None or points_deque[i] is None: continue
            radius = int(np.sqrt(len(points_deque) - i) * 2)
            cv2.circle(frame, points_deque[i], radius, color, cv2.FILLED)
            cv2.circle(frame, points_deque[i], radius + 2, (255, 255, 255), 1)