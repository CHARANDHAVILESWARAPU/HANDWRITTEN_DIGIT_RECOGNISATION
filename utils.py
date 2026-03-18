import cv2
import numpy as np
import logging
import os
from datetime import datetime
from typing import Dict, Any, Optional

# --- Constants & Colors (BGR format for OpenCV) ---
COLORS = {
    "DRAWING": (0, 255, 0),     # Green
    "PAUSE": (0, 255, 255),     # Yellow
    "CLEAR": (0, 0, 255),       # Red
    "TEXT": (255, 255, 255),    # White
    "BG": (0, 0, 0)             # Black
}

# --- Setup Logging ---
def setup_logger():
    """Configures the timestamped prediction logger."""
    os.makedirs('logs', exist_ok=True)
    logger = logging.getLogger('AirDrawPredictor')
    logger.setLevel(logging.INFO)
    
    # File handler
    fh = logging.FileHandler('logs/predictions.log')
    fh.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(formatter)
    
    if not logger.handlers:
        logger.addHandler(fh)
    return logger

logger = setup_logger()

def log_prediction(digit: int, confidence: float):
    """Logs a successful prediction to the file."""
    logger.info(f"Digit: {digit} | Confidence: {confidence*100:.2f}%")

def _draw_text_with_bg(img: np.ndarray, text: str, pos: tuple, 
                       font_scale: float, text_color: tuple, bg_color: tuple, alpha: float = 0.6):
    """Draws text with a semi-transparent background rectangle for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    
    # Background rectangle coordinates
    bg_rect_pt1 = (x - 10, y - text_h - 10)
    bg_rect_pt2 = (x + text_w + 10, y + baseline + 10)
    
    # Create semi-transparent overlay
    overlay = img.copy()
    cv2.rectangle(overlay, bg_rect_pt1, bg_rect_pt2, bg_color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    
    # Draw text
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)

def draw_hud(frame: np.ndarray, mode: str, result: Optional[Dict[str, Any]] = None):
    """
    Renders the Heads-Up Display (HUD) onto the webcam frame.
    """
    h, w = frame.shape[:2]
    
    # Top-left: Mode Indicator
    if mode:
        color = COLORS.get(mode, COLORS["TEXT"])
        _draw_text_with_bg(frame, f"MODE: {mode}", (30, 50), 1.0, color, COLORS["BG"])

    # Bottom-left: Gesture Guide
    guide_text = "Guide: Index=Draw | Index+Mid=Pause | Thumb=Clear"
    _draw_text_with_bg(frame, guide_text, (30, h - 30), 0.7, COLORS["TEXT"], COLORS["BG"])
    
    # Bottom-right: Last Prediction Result
    if result and result.get("digit") != -1:
        digit = result["digit"]
        conf = result["confidence"] * 100
        res_text = f"Result: {digit} ({conf:.1f}%)"
        
        # Color code the result based on confidence
        res_color = (0, 255, 0) if conf >= 85 else (0, 165, 255) # Green or Orange
        
        # Calculate position to align right
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(res_text, font, 1.2, 3)
        _draw_text_with_bg(frame, res_text, (w - tw - 40, h - 40), 1.2, res_color, COLORS["BG"], alpha=0.8)