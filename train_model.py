"""
Diabetic Retinopathy Detection - Model Training Script
Uses MobileNetV2 with Transfer Learning
Dataset: APTOS 2019 Blindness Detection (Kaggle)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# ─────────────────────────── CONFIG ────────────────────────────
IMG_SIZE     = 224
BATCH_SIZE   = 32
EPOCHS       = 30
NUM_CLASSES  = 5
LEARNING_RATE = 1e-4

CLASS_NAMES = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

# ─────────────────────── BUILD MODEL ───────────────────────────
def build_model():
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    # Freeze base initially
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model, base_model

# ─────────────────────── DATA LOADERS ──────────────────────────
def get_data_generators(data_dir):
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=0.2
    )
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )
    return train_gen, val_gen

# ──────────────────────── CALLBACKS ────────────────────────────
def get_callbacks():
    os.makedirs("model", exist_ok=True)
    return [
        ModelCheckpoint(
            "model/dr_model_best.h5",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(log_dir="logs/")
    ]

# ──────────────────────── FINE TUNING ──────────────────────────
def fine_tune(model, base_model, train_gen, val_gen, history1):
    print("\n🔧 Fine-tuning top layers of MobileNetV2...")
    base_model.trainable = True
    # Unfreeze only the top 30 layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE / 10),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )

    history2 = model.fit(
        train_gen,
        epochs=EPOCHS // 2,
        validation_data=val_gen,
        callbacks=get_callbacks()
    )
    return history2

# ──────────────────────── PLOT RESULTS ─────────────────────────
def plot_history(h1, h2=None):
    acc   = h1.history["accuracy"]
    val_a = h1.history["val_accuracy"]
    loss  = h1.history["loss"]
    val_l = h1.history["val_loss"]

    if h2:
        acc   += h2.history["accuracy"]
        val_a += h2.history["val_accuracy"]
        loss  += h2.history["loss"]
        val_l += h2.history["val_loss"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(len(acc))

    ax1.plot(epochs_range, acc,   label="Train Accuracy", color="#00d4ff")
    ax1.plot(epochs_range, val_a, label="Val Accuracy",   color="#ff6b6b")
    ax1.set_title("Model Accuracy", fontsize=14, fontweight="bold")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs_range, loss,  label="Train Loss", color="#00d4ff")
    ax2.plot(epochs_range, val_l, label="Val Loss",   color="#ff6b6b")
    ax2.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("model/training_history.png", dpi=150, bbox_inches="tight")
    print("📊 Training history saved to model/training_history.png")
    plt.show()

# ──────────────────────────── MAIN ─────────────────────────────
if __name__ == "__main__":
    # Point this to your dataset directory
    # Expected structure:
    # dataset/
    #   0_No_DR/
    #   1_Mild/
    #   2_Moderate/
    #   3_Severe/
    #   4_Proliferative_DR/
    DATA_DIR = "dataset"

    if not os.path.exists(DATA_DIR):
        print("⚠️  Dataset directory not found!")
        print("   Download APTOS 2019 from Kaggle and organize into class folders.")
        print("   Run: python prepare_dataset.py")
        exit(1)

    print("🔬 Diabetic Retinopathy Detection - Training")
    print("=" * 50)

    train_gen, val_gen = get_data_generators(DATA_DIR)
    print(f"✅ Classes: {train_gen.class_indices}")
    print(f"✅ Training samples: {train_gen.samples}")
    print(f"✅ Validation samples: {val_gen.samples}")

    model, base_model = build_model()
    model.summary()

    print("\n🚀 Phase 1: Training classifier head...")
    history1 = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=get_callbacks()
    )

    history2 = fine_tune(model, base_model, train_gen, val_gen, history1)

    model.save("model/dr_model_final.h5")
    print("\n✅ Model saved to model/dr_model_final.h5")

    plot_history(history1, history2)
    print("\n🎉 Training complete!")
