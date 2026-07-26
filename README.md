# 👁️ RetinaScan AI — Diabetic Retinopathy Detection

A deep learning web application for automated **Diabetic Retinopathy (DR) detection** from retinal fundus images using **MobileNetV2** transfer learning and **Flask**.

---

## 📸 Features

- 🧠 **5-Class DR Classification** — No DR → Proliferative DR
- 🗺️ **Grad-CAM Heatmaps** — Visual explainability showing which retinal regions influenced the prediction
- ⚙️ **Ben Graham Preprocessing** — Contrast-enhanced retinal image preprocessing
- 📊 **Confidence Breakdown** — Probability scores for all 5 severity classes
- 📋 **Clinical Recommendations** — Automated follow-up urgency and advice
- 🎨 **Stunning Dark UI** — Responsive, animated interface

---

## 🗂️ Project Structure

```
diabetic_retinopathy/
├── app.py                  ← Flask web application
├── train_model.py          ← Full training script (with fine-tuning)
├── create_demo_model.py    ← Quick demo model (no dataset needed)
├── prepare_dataset.py      ← APTOS dataset organizer
├── requirements.txt        ← Python dependencies
├── README.md
│
├── templates/
│   ├── index.html          ← Main UI page
│   └── about.html          ← About page
│
├── static/
│   └── uploads/            ← Uploaded images (auto-created)
│
├── model/                  ← Saved model files (auto-created)
│   ├── dr_model_best.h5    ← Best checkpoint
│   └── dr_model_final.h5   ← Final trained model
│
└── dataset/                ← APTOS dataset (you provide)
    ├── 0_No_DR/
    ├── 1_Mild/
    ├── 2_Moderate/
    ├── 3_Severe/
    └── 4_Proliferative_DR/
```

---

## ⚡ Quick Start

### 1. Clone / Download the Project
```bash
cd diabetic_retinopathy
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Create Demo Model (No dataset needed!)
```bash
python create_demo_model.py
```
> This downloads MobileNetV2 ImageNet weights and creates a ready-to-use model.

### 5. Run the App
```bash
python app.py
```

### 6. Open Browser
```
http://localhost:5000
```

---

## 🎓 Train with APTOS Dataset (Production)

### Step 1: Download Dataset
- Go to: https://www.kaggle.com/competitions/aptos2019-blindness-detection/data
- Download `train_images.zip` and `train.csv`
- Extract to the project root

### Step 2: Organize Dataset
```bash
python prepare_dataset.py
```

### Step 3: Train the Model
```bash
python train_model.py
```
> Training takes ~2–4 hours on GPU, ~8–12 hours on CPU.

---

## 🧠 Model Architecture

```
Input (224×224×3)
    │
MobileNetV2 (ImageNet pretrained, frozen initially)
    │
GlobalAveragePooling2D
    │
BatchNormalization
    │
Dense(512, ReLU) + Dropout(0.4)
    │
Dense(256, ReLU) + Dropout(0.3)
    │
Dense(5, Softmax)
    │
Output: [No DR, Mild, Moderate, Severe, Proliferative]
```

---

## 🔬 Preprocessing Pipeline

**Ben Graham Method:**
1. Resize to 224×224
2. Apply Gaussian blur (σ = img_size/30)
3. Weighted subtraction: `4×original - 4×blurred + 128`
4. Apply circular mask (focus on retinal area)
5. Normalize to [0, 1]

---

## 📊 DR Classification

| Stage | Name | Description |
|-------|------|-------------|
| 0 | No DR | No visible lesions |
| 1 | Mild NPDR | Microaneurysms only |
| 2 | Moderate NPDR | Hemorrhages, exudates |
| 3 | Severe NPDR | 4-quadrant hemorrhages, IRMA |
| 4 | Proliferative DR | Neovascularization, high blindness risk |

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main application UI |
| POST | `/predict` | Upload & classify image |
| GET | `/about` | About page |
| GET | `/health` | Health check + model status |

**POST /predict**
```
Form-data: file (image file)
Returns: JSON with class, confidence, heatmap, recommendations
```

---

## ⚠️ Disclaimer

This project is for **educational purposes only** and is NOT a certified medical device.
Do not use for actual clinical diagnosis. Consult a qualified ophthalmologist.

---

*Built with ❤️ using TensorFlow, Flask, MobileNetV2, and OpenCV*
