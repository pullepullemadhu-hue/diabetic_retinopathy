"""
create_demo_model.py
────────────────────
Creates a lightweight demo model for testing the Flask app
WITHOUT needing the full APTOS dataset.

Run this ONCE before launching the app if you haven't trained yet:
    python create_demo_model.py
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
import os

IMG_SIZE    = 224
NUM_CLASSES = 5

def build_model():
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False
    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x   = base(inp, training=False)
    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dense(512, activation="relu")(x)
    x   = layers.Dropout(0.4)(x)
    x   = layers.Dense(256, activation="relu")(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = Model(inp, out)
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

if __name__ == "__main__":
    os.makedirs("model", exist_ok=True)
    print("⏳ Downloading MobileNetV2 weights & building model...")
    model = build_model()
    model.save("model/dr_model_best.h5")
    print("✅ Demo model saved to model/dr_model_best.h5")
    print("   (This model has ImageNet weights only – predictions are approximate)")
    print("   Train with train_model.py + APTOS dataset for production accuracy.")
