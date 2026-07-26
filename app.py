"""
app.py – Diabetic Retinopathy Detection Flask App
Binary Classification: DR Present vs No DR
"""

import os, io, uuid, base64
import numpy as np
from PIL import Image
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import cv2, matplotlib
matplotlib.use("Agg")

app = Flask(__name__)
app.secret_key = "dr-detection-secret-2024"
UPLOAD_FOLDER      = os.path.join("static", "uploads")
ALLOWED_EXTS       = {"png", "jpg", "jpeg", "bmp", "tiff"}
IMG_SIZE           = 224
MODEL_PATH         = os.path.join("model", "dr_model_best.h5")
app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

RESULT_INFO = {
    "no_dr": {
        "label": "No Diabetic Retinopathy Detected", "short": "No DR",
        "badge": "NORMAL", "color": "#00d4a0", "icon": "✅",
        "description": "No signs of diabetic retinopathy detected. The retinal structures appear healthy with no visible lesions, microaneurysms, or hemorrhages.",
        "recommendation": "Continue routine eye exams annually. Maintain good blood sugar and blood pressure control. Follow a healthy diet and exercise regularly.",
        "urgency": "Routine Check-up", "follow_up": "12 months",
    },
    "dr": {
        "label": "Diabetic Retinopathy Detected", "short": "DR Present",
        "badge": "WARNING", "color": "#ff4444", "icon": "⚠️",
        "description": "Signs of diabetic retinopathy have been detected in this retinal image. Abnormal features such as microaneurysms, hemorrhages, or exudates may be present.",
        "recommendation": "Please consult an ophthalmologist or retinal specialist as soon as possible. Early treatment can prevent further vision loss. Optimize blood glucose and blood pressure immediately.",
        "urgency": "Consult a Doctor", "follow_up": "As soon as possible",
    },
}

model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        print(f"✅ Loading model from {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully")
    else:
        print(f"⚠️  Model not found. Run: python create_demo_model.py")

load_model()

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_blur    = cv2.GaussianBlur(img_resized, (0, 0), IMG_SIZE / 30)
    img_proc    = cv2.addWeighted(img_resized, 4, img_blur, -4, 128)
    mask = np.zeros(img_proc.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (IMG_SIZE//2, IMG_SIZE//2), int(IMG_SIZE*0.45), 1, -1)
    img_final = img_proc * mask[:, :, np.newaxis]
    arr = img_final.astype(np.float32) / 255.0
    return np.expand_dims(arr, axis=0), img_final

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTS

def generate_gradcam(img_array, model, class_idx):
    try:
        last_conv = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv = layer.name; break
        if not last_conv: return None
        grad_model = tf.keras.models.Model(inputs=model.inputs,
            outputs=[model.get_layer(last_conv).output, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array)
            loss = preds[:, class_idx]
        grads   = tape.gradient(loss, conv_out)
        pooled  = tf.reduce_mean(grads, axis=(0,1,2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap,0)/(tf.math.reduce_max(heatmap)+1e-8)
        heatmap = heatmap.numpy()
        hr = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
        hc = cv2.applyColorMap(np.uint8(255*hr), cv2.COLORMAP_JET)
        return cv2.cvtColor(hc, cv2.COLOR_BGR2RGB)
    except Exception as e:
        print(f"Grad-CAM error: {e}"); return None

def overlay_gradcam(img, heatmap, alpha=0.4):
    if heatmap is None: return img
    return (img*(1-alpha)+heatmap*alpha).astype(np.uint8)

def img_to_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

@app.route("/")
def index(): return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files: return jsonify({"error":"No file uploaded"}), 400
    file = request.files["file"]
    if not file.filename: return jsonify({"error":"No file selected"}), 400
    if not allowed_file(file.filename): return jsonify({"error":"Invalid file type"}), 400
    if model is None: return jsonify({"error":"Model not loaded. Run: python create_demo_model.py"}), 500

    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    img_array, processed_img = preprocess_image(filepath)
    raw_preds  = model.predict(img_array, verbose=0)[0]
    n_classes  = len(raw_preds)

    if n_classes == 2:
        # ── Proper binary model (trained with train_binary.py) ──
        # raw_preds = [prob_no_dr, prob_dr]
        prob_no_dr = float(raw_preds[0])
        prob_dr    = float(raw_preds[1])
        is_dr      = prob_dr > prob_no_dr   # simple majority is fine for binary
    else:
        # ── 5-class demo model fallback ──
        # Only say DR if class 0 is clearly NOT the top class
        prob_no_dr = float(raw_preds[0])
        prob_dr    = float(np.sum(raw_preds[1:]))
        top_class  = int(np.argmax(raw_preds))
        is_dr      = (top_class != 0) and (raw_preds[top_class] > raw_preds[0] + 0.15)

    key        = "dr" if is_dr else "no_dr"
    confidence = round((prob_dr if is_dr else prob_no_dr) * 100, 2)
    class_idx  = int(np.argmax(raw_preds))
    info       = RESULT_INFO[key]

    heatmap     = generate_gradcam(img_array, model, class_idx)
    overlay     = overlay_gradcam(processed_img, heatmap)
    heatmap_b64 = img_to_b64(overlay) if overlay is not None else None

    return jsonify({
        "result": key, "label": info["label"], "short": info["short"],
        "badge": info["badge"], "color": info["color"], "icon": info["icon"],
        "confidence": confidence, "description": info["description"],
        "recommendation": info["recommendation"], "urgency": info["urgency"],
        "follow_up": info["follow_up"],
        "prob_no_dr": round(prob_no_dr*100,2),
        "prob_dr":    round(prob_dr*100,2),
        "heatmap_b64":  heatmap_b64,
        "original_b64": img_to_b64(processed_img),
    })

@app.route("/about")
def about(): return render_template("about.html")

@app.route("/health")
def health(): return jsonify({"status":"ok","model_loaded":model is not None})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
