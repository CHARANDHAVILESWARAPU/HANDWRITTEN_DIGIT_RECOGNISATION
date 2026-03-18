import sys
import cv2
import time
import argparse
import numpy as np
from collections import deque

from mediapipe_tracker import HandTracker
from canvas_engine import VirtualCanvas
from predictor import DigitPredictor
from llm_engine import LLMEngine
from utils import log_prediction

from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QVBoxLayout, 
                             QWidget, QTextEdit, QProgressBar, QHBoxLayout)
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    prediction_signal = pyqtSignal(int, float, list)
    llm_signal = pyqtSignal(str)

    def __init__(self, camera_id, use_llm):
        super().__init__()
        self.camera_id = camera_id
        self.use_llm = use_llm
        self._run_flag = True

    def run(self):
        print("[INFO] Booting CV Engine...")
        tracker = HandTracker()
        canvas = VirtualCanvas(1280, 720) 
        predictor = DigitPredictor(model_path="models/mnist_cnn_model.h5")
        llm = LLMEngine(use_gemini=self.use_llm)
        
        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        state = {
            "trail": deque(maxlen=25),
            "last_draw_time": time.time(),
            "prev_x": None, "prev_y": None,
            "mode": "SEARCHING",
            "is_processing": False,
            "freeze_start_time": 0,
            "frozen_frame": None,
            "predicted_digits": []
        }

        # 1.5 seconds of stillness triggers the AI
        WAIT_TIME = 1.5 

        while self._run_flag:
            # --- THE 2-SECOND FREEZE HOLD ---
            if state["is_processing"]:
                display = state["frozen_frame"].copy()
                cv2.putText(display, "PROCESSING...", (400, 360), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 6)
                self.change_pixmap_signal.emit(display)
                
                if time.time() - state["freeze_start_time"] > 2.0:
                    state["is_processing"] = False
                    canvas.clear()
                    state["trail"].clear()
                    state["last_draw_time"] = time.time() + 9999
                
                time.sleep(0.05)
                continue

            ret, frame = cap.read()
            if not ret: continue
            
            frame = cv2.resize(cv2.flip(frame, 1), (1280, 720))
            landmarks = tracker.get_landmarks(frame)
            frame = tracker.find_hands(frame, draw=True)
            
            if landmarks:
                finger_states = tracker.get_finger_states(landmarks)
                tip = tracker.get_index_tip(landmarks)
                
                if finger_states["thumb_open"]:
                    canvas.clear()
                    state["trail"].clear()
                    state["mode"] = "CLEAR"
                    state["prev_x"], state["prev_y"] = None, None
                    state["last_draw_time"] = time.time() + 9999
                    
                elif finger_states["draw_mode"] and tip:
                    ix, iy = tip
                    if state["prev_x"] is not None:
                        # Only draw (and reset timer) if finger actually moved
                        dist = ((ix - state["prev_x"])**2 + (iy - state["prev_y"])**2)**0.5
                        if 5 < dist < 150: 
                            canvas.draw_point(ix, iy, state["prev_x"], state["prev_y"])
                            state["last_draw_time"] = time.time() # Reset timer only when drawing
                    
                    state["trail"].appendleft((ix, iy))
                    state["prev_x"], state["prev_y"] = ix, iy
                    state["mode"] = "DRAWING"
                    
                else:
                    state["prev_x"], state["prev_y"] = None, None
                    state["mode"] = "PAUSE"
                    if len(state["trail"]) > 0 and state["trail"][0] is not None:
                        state["trail"].appendleft(None)
            else:
                state["prev_x"], state["prev_y"] = None, None
                state["mode"] = "SEARCHING"

            display = canvas.get_overlay(frame)
            canvas.draw_trail(display, state["trail"], color=(0, 255, 170))

            # --- COUNTDOWN TIMER VISUALS ---
            time_passed = time.time() - state["last_draw_time"]
            if canvas.has_content() and time_passed > 0.5 and state["mode"] != "DRAWING":
                time_left = max(0, WAIT_TIME - time_passed)
                cv2.putText(display, f"Predicting in: {time_left:.1f}s", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 4)

                # TRIGGER PREDICTION
                if time_passed > WAIT_TIME:
                    crop = canvas.get_digit_crop()
                    if crop is not None:
                        result, pip_img = predictor.predict(crop)
                        digit, conf = result["digit"], result["confidence"]
                        
                        if digit != -1:
                            # Add PiP Debug Window
                            pip_resized = cv2.resize(pip_img, (150, 150), interpolation=cv2.INTER_NEAREST)
                            pip_colored = cv2.cvtColor(pip_resized, cv2.COLOR_GRAY2BGR)
                            display[20:170, 1110:1260] = pip_colored
                            cv2.putText(display, "AI Vision:", (1110, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                            # Freeze Screen
                            state["is_processing"] = True
                            state["freeze_start_time"] = time.time()
                            state["frozen_frame"] = display
                            
                            state["predicted_digits"].append(digit)
                            log_prediction(digit, conf)
                            self.prediction_signal.emit(digit, conf, result["all_probs"])
                            
                            if len(state["predicted_digits"]) >= 2:
                                llm_text = llm.interpret_sequence(state["predicted_digits"])
                                self.llm_signal.emit(llm_text)
                        
                        continue

            # HUD
            cv2.putText(display, f"MODE: {state['mode']}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            self.change_pixmap_signal.emit(display)

        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

class AppWindow(QMainWindow):
    def __init__(self, camera_id, use_llm):
        super().__init__()
        self.setWindowTitle("Air-Draw Digit Recognition Pro")
        self.setStyleSheet("background-color: #1e1e2e; color: #cdd6f4;")
        self.resize(1600, 760)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        self.video_label = QLabel(self)
        self.video_label.setFixedSize(1280, 720)
        self.video_label.setStyleSheet("background-color: black; border: 2px solid #89b4fa;")
        main_layout.addWidget(self.video_label)

        panel_layout = QVBoxLayout()
        panel_layout.setContentsMargins(20, 20, 20, 20)
        
        title = QLabel("✏️ Recognition Pad")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setStyleSheet("color: #89b4fa;")
        panel_layout.addWidget(title)

        self.history_box = QTextEdit()
        self.history_box.setReadOnly(True)
        self.history_box.setFont(QFont("Consolas", 12))
        self.history_box.setStyleSheet("background-color: #313244; border: none; padding: 10px;")
        panel_layout.addWidget(self.history_box)

        panel_layout.addWidget(QLabel("Confidence:"))

        self.conf_bar = QProgressBar()
        self.conf_bar.setMaximum(100)
        self.conf_bar.setStyleSheet("QProgressBar { border: 1px solid #cdd6f4; border-radius: 5px; text-align: center; } QProgressBar::chunk { background-color: #a6e3a1; }")
        panel_layout.addWidget(self.conf_bar)

        ai_title = QLabel("🤖 AI Interpretation:")
        ai_title.setFont(QFont("Arial", 12, QFont.Bold))
        ai_title.setStyleSheet("color: #89b4fa;")
        panel_layout.addWidget(ai_title)

        self.llm_box = QTextEdit()
        self.llm_box.setReadOnly(True)
        self.llm_box.setFixedHeight(100)
        self.llm_box.setFont(QFont("Arial", 11, QFont.StyleItalic))
        self.llm_box.setStyleSheet("background-color: #313244; color: #a6e3a1; border: none; padding: 10px;")
        self.llm_box.setText("Waiting for sequence...")
        panel_layout.addWidget(self.llm_box)

        main_layout.addLayout(panel_layout)

        self.thread = VideoThread(camera_id, use_llm)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.prediction_signal.connect(self.update_prediction)
        self.thread.llm_signal.connect(self.update_llm)
        self.thread.start()

    def update_image(self, cv_img):
        h, w, ch = cv_img.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_BGR888)
        self.video_label.setPixmap(QPixmap.fromImage(convert_to_Qt_format))

    def update_prediction(self, digit, conf, probs):
        conf_pct = conf * 100
        self.history_box.append(f"[{time.strftime('%H:%M:%S')}] Digit: {digit} (Conf: {conf_pct:.1f}%)")
        self.conf_bar.setValue(int(conf_pct))

    def update_llm(self, text):
        self.llm_box.setText(text)

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    window = AppWindow(args.camera_id, not args.no_llm)
    window.show()
    sys.exit(app.exec_())