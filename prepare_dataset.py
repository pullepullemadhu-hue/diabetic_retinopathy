"""
prepare_dataset.py
──────────────────
Helper script to organize the APTOS 2019 dataset into class folders.

Download from: https://www.kaggle.com/competitions/aptos2019-blindness-detection/data
Expected input:
  - train_images/  (folder of .png retinal fundus images)
  - train.csv      (columns: id_code, diagnosis)

Diagnosis mapping:
  0 → No DR
  1 → Mild DR
  2 → Moderate DR
  3 → Severe DR
  4 → Proliferative DR
"""

import os
import shutil
import pandas as pd
from tqdm import tqdm

CLASS_FOLDERS = {
    0: "dataset/0_No_DR",
    1: "dataset/1_Mild",
    2: "dataset/2_Moderate",
    3: "dataset/3_Severe",
    4: "dataset/4_Proliferative_DR"
}

def prepare(csv_path="train.csv", images_dir="train_images"):
    df = pd.read_csv(csv_path)
    print(f"📂 Found {len(df)} samples")
    print(df["diagnosis"].value_counts().sort_index())

    for folder in CLASS_FOLDERS.values():
        os.makedirs(folder, exist_ok=True)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Organizing"):
        src = os.path.join(images_dir, row["id_code"] + ".png")
        dst = os.path.join(CLASS_FOLDERS[row["diagnosis"]],
                           row["id_code"] + ".png")
        if os.path.exists(src):
            shutil.copy2(src, dst)

    print("\n✅ Dataset organized successfully!")
    for label, folder in CLASS_FOLDERS.items():
        count = len(os.listdir(folder))
        print(f"  Class {label}: {count} images  →  {folder}")

if __name__ == "__main__":
    prepare()
