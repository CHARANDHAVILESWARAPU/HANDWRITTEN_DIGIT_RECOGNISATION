import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def build_model() -> models.Sequential:
    """Builds the CNN architecture for digit recognition."""
    model = models.Sequential([
        layers.InputLayer(input_shape=(28, 28, 1)),
        
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        
        layers.Flatten(),
        
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def plot_metrics(history: tf.keras.callbacks.History):
    """Plots training and validation metrics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('training_metrics.png')
    print("[INFO] Metrics plot saved to 'training_metrics.png'")

def train_and_evaluate():
    """Main function to load data, train the model, and evaluate performance."""
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    model_path = 'models/mnist_cnn_model.h5'

    # Load and preprocess data
    print("[INFO] Loading MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

    print(f"[INFO] Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Data Augmentation
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )
    datagen.fit(X_train)

    model = build_model()
    model.summary()

    # Callbacks
    lr_reduction = callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        patience=3, 
        verbose=1, 
        factor=0.5, 
        min_lr=0.00001
    )
    
    early_stopping = callbacks.EarlyStopping(
        monitor='val_accuracy', 
        patience=5, 
        restore_best_weights=True,
        verbose=1
    )

    # Train
    print("[INFO] Starting training...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=128),
        epochs=30,
        validation_data=(X_test, y_test),
        callbacks=[lr_reduction, early_stopping],
        verbose=1
    )

    # Save Model
    model.save(model_path)
    print(f"[INFO] Model saved to {model_path}")

    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULT] Final Test Accuracy: {test_acc * 100:.2f}%\n")

    # Predictions for metrics
    y_pred = np.argmax(model.predict(X_test), axis=1)
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    plot_metrics(history)

if __name__ == "__main__":
    train_and_evaluate()