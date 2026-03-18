import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import mnist
from sklearn.metrics import classification_report, accuracy_score
from typing import List

def validate_and_retrain(model_path: str = "models/mnist_cnn_model.h5"):
    """
    Evaluates the model on the full test set. If any digit class has < 97% accuracy,
    it automatically isolates that class, applies heavy augmentation, and fine-tunes.
    """
    print(f"[INFO] Loading model from {model_path}...")
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    print("[INFO] Loading MNIST test data...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    
    print("[INFO] Running baseline predictions...")
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    overall_acc = accuracy_score(y_test, y_pred)
    print(f"\n[RESULT] Overall Test Accuracy: {overall_acc * 100:.2f}%\n")

    # Analyze per-digit accuracy
    low_acc_digits: List[int] = []
    print("--- Per-Digit Accuracy ---")
    for digit in range(10):
        idx = np.where(y_test == digit)[0]
        digit_acc = accuracy_score(y_test[idx], y_pred[idx])
        print(f"Digit {digit}: {digit_acc * 100:.2f}%")
        if digit_acc < 0.97:
            low_acc_digits.append(digit)

    if not low_acc_digits:
        print("\n[SUCCESS] All digits meet the >= 97% accuracy threshold. Deployment ready.")
        return

    print(f"\n[WARNING] Digits {low_acc_digits} fell below 97% accuracy.")
    print("[INFO] Initiating targeted fine-tuning with heavy augmentation...")

    # Prepare retraining data (only the weak digits)
    X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    mask = np.isin(y_train, low_acc_digits)
    X_retrain = X_train[mask]
    y_retrain = y_train[mask]

    # Apply HEAVY augmentation specifically to these problematic classes
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        shear_range=0.15
    )

    # Recompile with a lower learning rate for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print(f"[INFO] Fine-tuning on {len(X_retrain)} augmented samples...")
    model.fit(
        datagen.flow(X_retrain, y_retrain, batch_size=64),
        epochs=5,
        verbose=1
    )

    print("[INFO] Saving fine-tuned model...")
    model.save(model_path)
    
    # Recursive call to verify the fix worked
    print("\n[INFO] Re-validating updated model...")
    validate_and_retrain(model_path)

if __name__ == "__main__":
    validate_and_retrain()