from __future__ import annotations

import pickle
from pathlib import Path
from typing import List
import cv2
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"
import tensorflow as tf
import numpy as np 
from tensorflow.keras.models import load_model
from settings import (
    ANGLE_CLASSES_PATH,
    ANGLE_MODEL_PATH,
    DEMO_IMAGES_DIR,
    resolve_resource_path,
)

IMG_SIZE = (224, 224)  # (width, height) – must match the size used during training
SUPPORTED_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png")
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 直接指定されたパス
MODEL_PATH = resolve_resource_path("cnn_final.keras", env_path=ANGLE_MODEL_PATH)
CLASSES_PATH = resolve_resource_path("classes.pkl", env_path=ANGLE_CLASSES_PATH)
IMG_DIR = DEMO_IMAGES_DIR.resolve()

def load_classes(pkl_path: Path):
    with pkl_path.open("rb") as f:
        data = pickle.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        if all(isinstance(k, int) for k in data):
            return [data[k] for k in sorted(data)]
        return sorted(data, key=data.get)

    raise ValueError(f"このクラスの形式はサポートしていません {pkl_path}")

def preprocess_image(path: Path):
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"画像ファイルを読み込めませんでした: {path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_res = cv2.resize(img_rgb, IMG_SIZE).astype("float32")
    # NOTE: Do *not* divide by 255 here because the original notebook did not.
    return img_res

def predict_image(path: Path, model, class_labels: List[str]):
    img_tensor = preprocess_image(path)[None, ...]
    probs = model.predict(img_tensor, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_labels[idx]

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    if not CLASSES_PATH.exists():
        raise FileNotFoundError(CLASSES_PATH)
    if not IMG_DIR.is_dir():
        raise NotADirectoryError(IMG_DIR)

    print(f"Loading model  : {MODEL_PATH}")
    model = load_model(MODEL_PATH, compile=False)

    print(f"Loading classes: {CLASSES_PATH}")
    class_labels = load_classes(CLASSES_PATH)

    img_paths = [p for pattern in SUPPORTED_EXTENSIONS for p in IMG_DIR.glob(pattern)]
    img_paths.sort()

    if not img_paths:
        print(f"No images with extensions {SUPPORTED_EXTENSIONS} found in {IMG_DIR}")
        return

    for p in img_paths:
        label = predict_image(p, model, class_labels)
        print(f"{p.name}: [{label}]")

if __name__ == "__main__":
    main()
