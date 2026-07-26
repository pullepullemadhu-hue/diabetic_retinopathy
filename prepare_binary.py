"""
prepare_binary.py
─────────────────
Converts ANY of these dataset formats into binary DR / No DR folders:

FORMAT A — APTOS/Kaggle (train.csv + train_images/)
FORMAT B — Already organized in 5 folders (0_No_DR, 1_Mild, 2_Moderate...)
FORMAT C — IDRiD or any CSV with columns: image, label (0-4)

Run: python prepare_binary.py
"""

import os, shutil, glob
import pandas as pd
from tqdm import tqdm

OUT_NO_DR = "dataset_binary/0_No_DR"
OUT_DR    = "dataset_binary/1_DR"

def setup():
    os.makedirs(OUT_NO_DR, exist_ok=True)
    os.makedirs(OUT_DR,    exist_ok=True)

def from_csv(csv_path="train.csv", img_dir="train_images", ext=".png"):
    """Format A — Kaggle APTOS style"""
    setup()
    df  = pd.read_csv(csv_path)
    col = "diagnosis" if "diagnosis" in df.columns else df.columns[1]
    ok = err = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Copying"):
        src = os.path.join(img_dir, str(row.iloc[0]) + ext)
        dst = OUT_NO_DR if int(row[col]) == 0 else OUT_DR
        if os.path.exists(src):
            shutil.copy2(src, dst); ok += 1
        else:
            err += 1
    print(f"✅ Copied {ok} images ({err} missing)")

def from_5class_folders(base="dataset"):
    """Format B — already in 5 class folders"""
    setup()
    mapping = {
        "0_No_DR": OUT_NO_DR,
        "1_Mild":  OUT_DR,
        "2_Moderate": OUT_DR,
        "3_Severe":   OUT_DR,
        "4_Proliferative_DR": OUT_DR,
    }
    for folder, dst in mapping.items():
        src_dir = os.path.join(base, folder)
        if not os.path.exists(src_dir):
            continue
        imgs = glob.glob(src_dir + "/*.*")
        for img in tqdm(imgs, desc=f"  {folder}"):
            shutil.copy2(img, dst)

def summary():
    no_dr = len(os.listdir(OUT_NO_DR))
    dr    = len(os.listdir(OUT_DR))
    print(f"\n📊 dataset_binary/")
    print(f"   0_No_DR : {no_dr} images")
    print(f"   1_DR    : {dr}    images")
    print(f"   Total   : {no_dr + dr}")
    print(f"\n✅ Run: python train_binary.py")

if __name__ == "__main__":
    print("Choose your dataset format:")
    print("  1 → Kaggle APTOS (train.csv + train_images/)")
    print("  2 → Already in 5 class folders (dataset/)")
    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        from_csv()
    elif choice == "2":
        from_5class_folders()
    else:
        print("Invalid choice")
        exit(1)

    summary()
