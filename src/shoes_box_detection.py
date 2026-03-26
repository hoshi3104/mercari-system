# === [MARK] imports ===
# shoes_box_feature.py
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import keras
from keras.applications.vgg16 import preprocess_input as vgg16_pre
from settings import (
    BOX_CLASSES_PATH,
    BOX_MODEL_PATH,
    resolve_resource_path,
)


# ---- ログ抑制（任意） ----
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

# ==== ユーザ設定（必要に応じて書き換え） ==========================
MODEL_PATH   = resolve_resource_path("box_cnn_final.keras", "cnn_final.keras", env_path=BOX_MODEL_PATH)
CLASSES_PATH = resolve_resource_path("box_classes.pkl", "classes.pkl", env_path=BOX_CLASSES_PATH)
IMG_SIZE     = (224, 224)   # 学習時と同じサイズ
THRESHOLD    = 0.5          # sigmoid 二値のしきい値
# ==================================================================


# === [MARK] クラス読み込みユーティリティ ===========================
def load_classes(pkl_path: Path) -> List[str]:
    """
    classes.pkl からクラス順序を復元。
    - list の場合: そのまま返す
    - dict の場合: keyがintならソート順で並べ替え、そうでなければ value で昇順
    """
    with pkl_path.open("rb") as f:
        data = pickle.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if all(isinstance(k, int) for k in data):
            return [data[k] for k in sorted(data)]
        # value 小さい順が先頭になるように
        return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1])]

    raise ValueError(f"サポート外のクラス形式です: {type(data)}")
# ==================================================================


# === [MARK] モデル読み込み =========================================
def load_box_model(
    model_path: Path = MODEL_PATH,
    classes_path: Path = CLASSES_PATH,
) -> Tuple[object, List[str]]:
    """
    箱有無判定モデルとクラスラベルを読み込む。
    VGG16 の preprocess を custom_objects に登録して互換読み込み。
    """
    if not model_path.exists():
        raise FileNotFoundError(f"モデルが見つかりません: {model_path}")
    if not classes_path.exists():
        raise FileNotFoundError(f"クラスファイルが見つかりません: {classes_path}")

    model = keras.saving.load_model(model_path, custom_objects={"preprocess_input": vgg16_pre}, compile=False, safe_mode=False)
    classes = load_classes(classes_path)
    return model, classes
# ==================================================================


# === [MARK] 画像→予測ラベル =======================================
def _preprocess_image(image_path: str) -> np.ndarray:
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_res = cv2.resize(img_rgb, IMG_SIZE).astype("float32")
    # 学習コードが 255 で割っていない前提に合わせて、そのまま返す
    return img_res

def predict_box_label(
    image_path: str,
    model,
    classes: List[str],
    threshold: float = THRESHOLD,
) -> Tuple[str, float]:
    """
    画像1枚の「靴の箱の有無」を推定。
    返り値: (label, confidence)
      - label: 'box' or 'nobox'（学習時の classes に依存）
      - confidence: そのラベルの確信度 (0..1)
    """
    x = _preprocess_image(image_path)[None, ...]  # (1,H,W,3)
    # 出力は sigmoid の1ユニット想定
    prob = float(model.predict(x, verbose=0)[0][0])
    idx = 1 if prob >= threshold else 0
    conf = prob if idx == 1 else (1.0 - prob)
    return classes[idx], conf
# ==================================================================


# === [MARK] 最終API: DataFrame (1行×1列, 列名『靴の箱の有無』) =======
def box_feature_from_image(
    image_path: str,
    model=None,
    classes: List[str] | None = None,
    threshold: float = THRESHOLD,
    as_binary: bool = False,
) -> pd.DataFrame:
    """
    画像1枚から 1行×1列の特徴量 DataFrame を返す。
      - 列名: 『靴の箱の有無』
      - 値  : 'box' / 'nobox'（as_binary=True の場合は 1/0）

    as_binary=True のとき:
      'box'   -> 1
      'nobox' -> 0
    """
    # モデル／クラス未指定なら既定パスから読み込み
    if model is None or classes is None:
        model, classes = load_box_model()

    label, _conf = predict_box_label(image_path, model, classes, threshold)

    if as_binary:
        value = 1 if label == "box" else 0
    else:
        value = label

    df = pd.DataFrame([{"靴の箱の有無": value}])
    return df
