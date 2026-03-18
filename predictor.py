import cv2
import numpy as np
import tensorflow as tf
from scipy.ndimage import center_of_mass
from typing import Dict, Any, Tuple

class DigitPredictor:
    def __init__(self, model_path: str = "models/mnist_cnn_model.h5"):
        self.model_path = model_path
        try:
            self.model = tf.keras.models.load_model(self.model_path)
        except Exception as e:
            print(f"[ERROR] Model load failed: {e}")
            self.model = None

    def _preprocess(self, tight_crop: np.ndarray) -> np.ndarray:
        # Safeguard against empty or microscopic noise
        if tight_crop is None or tight_crop.shape[0] < 10 or tight_crop.shape[1] < 10:
            return np.zeros((28, 28), dtype=np.uint8)

        # 1. CRITICAL FIX: Resize FIRST before doing anything else.
        # This eliminates the "Scale Variance" bug. Every digit is now forced to a max dimension of 20px.
        h, w = tight_crop.shape
        if h > w:
            new_h, new_w = 20, max(1, int(np.round(20 * w / h)))
        else:
            new_h, new_w = max(1, int(np.round(20 * h / w))), 20

        resized = cv2.resize(tight_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 2. Now that the scale is locked at ~20x20, we apply a tiny 2x2 dilation.
        # This perfectly mimics the 2-pixel stroke width of an MNIST pencil drawing.
        _, thresh = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((2, 2), np.uint8)
        thickened = cv2.dilate(thresh, kernel, iterations=1)

        # 3. Place the thickened 20px digit strictly in the center of a 28x28 black canvas
        padded = np.zeros((28, 28), dtype=np.uint8)
        start_x = (28 - new_w) // 2
        start_y = (28 - new_h) // 2
        padded[start_y:start_y+new_h, start_x:start_x+new_w] = thickened

        # 4. Center of Mass (Gravity Shift) - Vital for numbers like '1' and '7'
        cy, cx = center_of_mass(padded)
        if not np.isnan(cy) and not np.isnan(cx):
            M = np.float32([[1, 0, 14.0 - cx], [0, 1, 14.0 - cy]])
            final_img = cv2.warpAffine(padded, M, (28, 28))
        else:
            final_img = padded

        # 5. Final Gaussian Blur to simulate anti-aliased pencil edges
        final_img = cv2.GaussianBlur(final_img, (3, 3), 0)

        return final_img

    def predict(self, canvas_crop: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
        if self.model is None or canvas_crop is None:
            return {"digit": -1, "confidence": 0.0, "all_probs": [0.0] * 10}, np.zeros((28, 28), dtype=np.uint8)

        processed_img = self._preprocess(canvas_crop)
        
        # If preprocessing resulted in a completely black image, reject it
        if not np.any(processed_img):
             return {"digit": -1, "confidence": 0.0, "all_probs": [0.0] * 10}, processed_img

        tensor = np.expand_dims(processed_img.astype(np.float32) / 255.0, axis=(0, -1))
        predictions = self.model.predict(tensor, verbose=0)[0]
        
        digit = int(np.argmax(predictions))
        confidence = float(predictions[digit])

        return {"digit": digit, "confidence": confidence, "all_probs": predictions.tolist()}, processed_img