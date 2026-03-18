import os
import glob
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, accuracy_score

def load_real_world_data(data_dir: str = "real_world_samples"):
    """
    Loads custom real-world drawn digits. 
    Expected format: real_world_samples/digit_*.png (e.g., 7_sample01.png)
    """
    images = []
    labels = []
    
    if not os.path.exists(data_dir):
        print(f"[WARNING] Directory {data_dir} not found. Create it and add .png images to test domain adaptation.")
        return np.array([]), np.array([])

    for filepath in glob.glob(os.path.join(data_dir, "*.png")):
        # Extract label from filename (e.g., "7_img.png" -> 7)
        filename = os.path.basename(filepath)
        try:
            label = int(filename.split('_')[0])
        except ValueError:
            continue
            
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (28, 28))
            img = img.astype('float32') / 255.0
            images.append(img)
            labels.append(label)
            
    return np.array(images).reshape(-1, 28, 28, 1), np.array(labels)

def test_and_adapt(model_path: str = "models/mnist_cnn_model.h5"):
    X_real, y_real = load_real_world_data()
    
    if len(X_real) == 0:
        return

    print(f"[INFO] Loaded {len(X_real)} real-world samples.")
    model = tf.keras.models.load_model(model_path)
    
    y_pred = np.argmax(model.predict(X_real, verbose=0), axis=1)
    acc = accuracy_score(y_real, y_pred)
    
    print(f"[RESULT] Real-World Accuracy: {acc * 100:.2f}%")
    print("Confusion Matrix:")
    print(confusion_matrix(y_real, y_pred))
    
    if acc < 0.90:
        print("[WARNING] Real-world accuracy < 90%. Applying Domain Adaptation...")
        
        # Freeze early layers to retain feature extraction, fine-tune dense layers
        for layer in model.layers[:-4]:
            layer.trainable = False
            
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                      loss='sparse_categorical_crossentropy', metrics=['accuracy'])
                      
        print("[INFO] Retraining on real-world data for 10 epochs...")
        model.fit(X_real, y_real, epochs=10, batch_size=8, validation_split=0.1, verbose=1)
        
        # Unfreeze and save
        for layer in model.layers:
            layer.trainable = True
            
        model.save(model_path)
        print(f"[INFO] Domain-adapted model saved to {model_path}.")
    else:
        print("[SUCCESS] Real-world performance is optimal.")

if __name__ == "__main__":
    test_and_adapt()