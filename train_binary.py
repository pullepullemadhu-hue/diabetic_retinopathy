"""
train_binary.py — Fast Binary DR Training
Trains in ~20 min on CPU, ~5 min on GPU
Dataset structure needed:
  dataset/
    0_No_DR/      ← all No DR images
    1_DR/         ← all DR images (mild+moderate+severe+proliferative)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

IMG_SIZE   = 224
BATCH_SIZE = 16
EPOCHS     = 20

# ── BUILD BINARY MODEL ─────────────────────────────────────────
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
    x   = layers.Dense(256, activation="relu")(x)
    x   = layers.Dropout(0.4)(x)
    out = layers.Dense(2, activation="softmax")(x)  # 2 classes: No DR, DR

    model = Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base

# ── DATA ───────────────────────────────────────────────────────
def get_generators(data_dir):
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        horizontal_flip=True,
        zoom_range=0.15,
        validation_split=0.2
    )
    val_gen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    train = train_gen.flow_from_directory(
        data_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="training", shuffle=True
    )
    val = val_gen.flow_from_directory(
        data_dir, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="validation", shuffle=False
    )
    return train, val

# ── MAIN ───────────────────────────────────────────────────────
if __name__ == "__main__":
    DATA_DIR = "dataset_binary"

    if not os.path.exists(DATA_DIR):
        print("❌ dataset_binary/ folder not found!")
        print("   Run: python prepare_binary.py first")
        exit(1)

    print("🔬 Binary DR Training Started")
    train, val = get_generators(DATA_DIR)
    print(f"✅ Classes: {train.class_indices}")
    print(f"   Train: {train.samples} | Val: {val.samples}")

    model, base = build_model()
    os.makedirs("model", exist_ok=True)

    # Phase 1 — train head only
    print("\n🚀 Phase 1: Training classifier head (10 epochs)...")
    h1 = model.fit(train, epochs=10, validation_data=val, callbacks=[
        ModelCheckpoint("model/dr_model_best.h5", monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
    ])

    # Phase 2 — fine tune
    print("\n🔧 Phase 2: Fine-tuning top layers...")
    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    h2 = model.fit(train, epochs=10, validation_data=val, callbacks=[
        ModelCheckpoint("model/dr_model_best.h5", monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ])

    model.save("model/dr_model_final.h5")
    print("\n✅ Model saved! Final val accuracy:",
          round(max(h2.history["val_accuracy"]) * 100, 2), "%")
    print("🎉 Run: python app.py")
