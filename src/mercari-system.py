# 各ライブラリのインポート
from __future__ import annotations
import os, io, re, uuid, base64, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", message=".*reset_default_graph.*")
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from dataclasses import dataclass
import hashlib
import pandas as pd
pd.set_option('display.max_columns', None)
from prompt_rules import build_prompt_from_bad_items
from color_scheme_selector import select_colors_for_brand
from openai import OpenAI
import streamlit as st
from PIL import Image, ImageOps
import keras
from keras.applications.vgg16 import preprocess_input as vgg16_pre
import xgboost as xgb
from ultralytics import YOLO
import shoes_angle_detection as angle_mod
from color_definitions import color_en_to_ja
import shoes_box_detection as box_mod
import shoes_background_color_extraction as color_mod
from shoes_background_color_extraction import load_models as load_color_models
from angle_features import angle_features_from_image_fixed12
import numpy as np
import shap
from color_layout_features import build_color_layout_df, build_X_for_xgb
import re
import torch
from settings import (
    ASSETS_DIR,
    DETECT_DIR,
    MERCARI_BG_CSV_PATH,
    MERCARI_SAVE_DIR,
    OPENAI_API_KEY,
    OPENAI_IMAGE_MODEL,
    SAM_CHECKPOINT_PATH,
    resolve_resource_path,
)
warnings.filterwarnings("ignore", message=".*tf.placeholder is deprecated.*")

# ページ設定
st.set_page_config(page_title="出品画像の解析＆改善提案", layout="centered")

COLOR_EN_TO_JA = color_en_to_ja

# =========================================================
# ★ 追加：学籍番号入力 → 学籍番号ごとの保存フォルダを用意
# =========================================================
BASE_SAVE_DIR = Path(MERCARI_SAVE_DIR)
BASE_SAVE_DIR.mkdir(parents=True, exist_ok=True)

_STUDENT_ID_ALLOWED = re.compile(r"[^0-9A-Za-z_\-]+")

def sanitize_student_id(s: str) -> str:
    """学籍番号をフォルダ名/ファイル名に安全に使える形へ（英数-_ 以外は _ に）"""
    s = (s or "").strip()
    s = _STUDENT_ID_ALLOWED.sub("_", s)
    s = s.strip("_")
    return s[:64]  # 長すぎ防止

def sanitize_brand_token(brand: str) -> str:
    """ブランド名をファイル名に安全に使える短いトークンへ"""
    b = (brand or "").strip().lower().replace(" ", "_")
    b = sanitize_student_id(b)  # 既存の sanitize_student_id を流用（英数-_以外は _）
    return b if b else "other"

def init_student_dirs(student_id: str) -> Dict[str, Path]:
    """学籍番号フォルダと配下の保存先を作成して返す"""
    root = BASE_SAVE_DIR / student_id
    input_dir = root / "input_images"
    analysis_dir = root / "analysis_images"
    gen_dir = root / "generated_images"
    input_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)
    return {"root": root, "input": input_dir, "analysis": analysis_dir, "generated": gen_dir}

def ensure_student_ready() -> None:
    """学籍番号入力を廃止し、固定IDで保存先を準備する（初回のみ）"""

    # state 初期化（setdefaultで毎回リセットしない）
    st.session_state.setdefault("student_id_confirmed", False)
    st.session_state.setdefault("student_id", "")
    st.session_state.setdefault("student_dirs", None)
    st.session_state.setdefault("upload_seq", 0)
    st.session_state.setdefault("gen_seq", 0)
    st.session_state.setdefault("current_upload_seq", None)
    st.session_state.setdefault("current_upload_basestem", None)

    # 画像関連状態（なければ作るだけ）
    st.session_state.setdefault("analysis_image_path", None)
    st.session_state.setdefault("uploaded_image_path", None)
    st.session_state.setdefault("uploaded_file_id", None)
    st.session_state.setdefault("analysis_done", False)
    st.session_state.setdefault("generation_done", False)
    st.session_state.setdefault("bad_items", [])
    st.session_state.setdefault("generated_image_path", None)
    st.session_state.setdefault("shoes_L", None)
    st.session_state.setdefault("shoes_a", None)
    st.session_state.setdefault("shoes_b", None)
    st.session_state.setdefault("shoes_top1_name", None)
    st.session_state.setdefault("final_prompt", "")

    # 初回だけ、自動で固定IDを確定してディレクトリ作成
    if not st.session_state["student_id_confirmed"]:
        sid = "default"  # ← 学籍番号なし運用の固定ID（必要なら "session" 等に変更）
        st.session_state["student_id"] = sid
        st.session_state["student_dirs"] = init_student_dirs(sid)
        st.session_state["student_id_confirmed"] = True

    # 表示（学籍番号という言い方を避ける）
    st.caption(f"保存先: {st.session_state['student_dirs']['root']}")



# 英単語の前後が英字でないときのみマッチ（_ や 数字、日本語の直後でもOK）
_COLOR_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])("
    r"yellow[ _-]?green|yellowgreen|red|blue|yellow|green|olive|purple|pink|orange|white|black|gray|grey|brown"
    r")(?![A-Za-z])",
    flags=re.IGNORECASE,
)

def translate_colors_in_text(text: str) -> str:
    """文字列内の13色英語トークンを日本語に置換（大文字小文字/区切り差異に対応）"""
    def _norm(key: str) -> str:
        k = key.lower().replace("_", " ").replace("-", " ")
        if k.replace(" ", "") == "yellowgreen":
            return "yellow green"
        return k
    return _COLOR_TOKEN_RE.sub(lambda m: COLOR_EN_TO_JA.get(_norm(m.group(1)), m.group(0)), str(text))

# 日本語・英語・混在パターンをできるだけ広く吸収
_BG_OCC_JP = re.compile(
    r"(背景.*?色).*?(?:第)?([１２３123])(?:位|目)?(?:の)?\s*(?:占有|割合|比率)",
    flags=re.IGNORECASE | re.DOTALL,
)
_BG_OCC_EN = re.compile(
    r"(?:bg|background)[ _-]?(?:col(?:or)?|clr)?[ _-]?(?:top|rank)?\s*([123])(?:st|nd|rd)?"
    r".*?(?:ratio|share|coverage|pct|percent)",
    flags=re.IGNORECASE | re.DOTALL,
)
_BG_OCC_GENERIC = re.compile(
    r"color[ _-]?([123]).*?(?:ratio|share|pct)",
    flags=re.IGNORECASE | re.DOTALL,
)

def _parse_bg_occupancy_rank(feat_name: str) -> int | None:
    """特徴名から 背景色◯位の占有率 の '◯(1/2/3)' を推定して返す"""
    s = str(feat_name)
    m = _BG_OCC_JP.search(s)
    if m:
        d = m.group(2)
        return {"１":1, "２":2, "３":3, "1":1, "2":2, "3":3}.get(d)
    m = _BG_OCC_EN.search(s) or _BG_OCC_GENERIC.search(s)
    if m:
        try:
            r = int(m.group(1))
            return r if r in (1,2,3) else None
        except Exception:
            return None
    return None

# --- 背景代表色 / 背景画像色 の rank 判定（1/2/3） ---
_BG_REP_COLOR_JP = re.compile(r"背景代表色\s*([１２３123])\s*位", flags=re.IGNORECASE)
_BG_IMG_COLOR_JP = re.compile(r"背景画像色\s*([１２３123])\s*位", flags=re.IGNORECASE)

# 英語っぽい命名も雑に吸収（例: bg_rep_color_top1_..., background_image_color_top2_...）
_BG_REP_COLOR_EN = re.compile(
    r"(?:bg|background).*?(?:rep|representative|dominant|primary).*?col(?:or)?.*?(?:top|rank)?\s*([123])",
    flags=re.IGNORECASE,
)
_BG_IMG_COLOR_EN = re.compile(
    r"(?:bg|background).*?(?:image).*?col(?:or)?.*?(?:top|rank)?\s*([123])",
    flags=re.IGNORECASE,
)

def _digit_123(d: str) -> int | None:
    return {"１": 1, "２": 2, "３": 3, "1": 1, "2": 2, "3": 3}.get(str(d))

def _parse_bg_rep_color_rank(feat_name: str) -> int | None:
    s = str(feat_name)
    m = _BG_REP_COLOR_JP.search(s)
    if m:
        return _digit_123(m.group(1))
    m = _BG_REP_COLOR_EN.search(s)
    if m:
        return _digit_123(m.group(1))
    return None

def _parse_bg_image_color_rank(feat_name: str) -> int | None:
    s = str(feat_name)
    m = _BG_IMG_COLOR_JP.search(s)
    if m:
        return _digit_123(m.group(1))
    m = _BG_IMG_COLOR_EN.search(s)
    if m:
        return _digit_123(m.group(1))
    return None

def _dedupe_group_key(feat_name: str) -> str | None:
    """
    ここで「同種特徴は1回だけ」にする単位を決める。
    - 水平角度_* は1回だけ
    - 垂直角度_* は1回だけ
    - 背景占有率(1/2/3位) は1回だけ
    - 背景代表色(1/2/3位) は1回だけ
    - 背景画像色(1/2/3位) は1回だけ
    """
    s = str(feat_name)

    # 角度：水平/垂直それぞれ1回だけ（例の被りを解消）
    if s.startswith("水平角度_"):
        return "angle_horizontal"
    if s.startswith("垂直角度_"):
        return "angle_vertical"
    if s == "角度_その他":
        return "angle_other"

    # 背景占有率（既存パーサでrankが取れれば同グループ）
    if _parse_bg_occupancy_rank(s) is not None:
        return "bg_occupancy"

    # 背景画像色（1/2/3位で被るのでまとめる）
    if _parse_bg_image_color_rank(s) is not None:
        return "bg_img_color"

    return None

def headline_override_for_bg_occupancy(feat_name: str, default_headline: str) -> str:
    """背景色占有率系なら見出しを『高すぎ/低すぎ』に置換。該当しなければ既定の見出しを返す"""
    rank = _parse_bg_occupancy_rank(feat_name)
    if rank == 1:
        return "背景が単色すぎる"
    if rank in (2, 3):
        return f"背景が単色寄りである"
    return default_headline

def _fixed_headline_for_feature(
    fname: str,
    raw_v: float,
    shoes_top1: str | None = None,
) -> str:
    """
    Return a short fixed headline based on feature name and value.
    Designed for UI readability regardless of rule length.
    """
    name = str(fname)

    # Background image color
    if _parse_bg_image_color_rank(name) in (1, 2, 3):
        return "Background color does not match the shoes"

    # Background color occupancy
    r = _parse_bg_occupancy_rank(name)
    if r == 1:
        return "Background is too monochrome"
    if r in (2, 3):
        return "Background is mostly monochrome"

    # Angle
    if name.startswith("水平角度_") or name.startswith("垂直角度_") or name == "角度_その他":
        return "Shooting angle is inappropriate"

    # Binary features
    try:
        v_bin = int(round(float(raw_v)))
    except Exception:
        v_bin = 0

    if name == "靴の箱の有無":
        return "The box is too prominent" if v_bin == 1 else "The box is not visible"

    if name == "類似色フラグ":
        return "Background blends with the shoes" if v_bin == 1 else "Visual consistency is weak"

    if name == "補色フラグ":
        return "Colors are too strong" if v_bin == 1 else "Color contrast is weak"

    if name in ("背景有彩_靴有彩", "背景有彩_靴無彩", "背景無彩_靴有彩", "背景無彩_靴無彩"):
        return "Poor color balance between background and shoes"

    if name in ("背景色温度_温", "背景色温度_中", "背景色温度_寒"):
        if name == "背景色温度_温":
            return "Background is too warm" if v_bin == 1 else "Background is too cool"
        if name == "背景色温度_寒":
            return "Background is too cool" if v_bin == 1 else "Background is too warm"
        return "Background color tone is unclear"

    # Continuous values
    def _fv() -> float | None:
        try:
            return float(raw_v)
        except Exception:
            return None

    v = _fv()

    if name == "靴の占有率" and v is not None:
        if v < 0.15:
            return "Shoes are far too small"
        if v < 0.25:
            return "Shoes appear small"
        if v >= 0.75:
            return "Shoes are far too large"
        if v >= 0.55:
            return "Shoes appear slightly large"
        return "Shoe size balance"

    if name == "背景平均明度(L値)" and v is not None:
        if v < 40.0:
            return "Background is too dark"
        if v >= 80.0:
            return "Background is too bright"
        return "Background brightness"

    if name == "背景の彩度半径C" and v is not None:
        if v < 5.0:
            return "Background is too colorless"
        if v >= 50.0:
            return "Background is too flashy"
        if v >= 25.0:
            return "Background is somewhat flashy"
        return "Background saturation"

    if name == "明度コントラスト(背景-靴)" and v is not None:
        if v < -10.0:
            return "Overall image is too dark"
        if v < 0.0:
            return "Background is darker than the shoes"
        if v < 5.0:
            return "Brightness contrast is weak"
        if v < 12.0:
            return "Brightness contrast is slightly strong"
        return "Brightness contrast is too strong"

    if name == "彩度コントラスト(背景-靴)" and v is not None:
        if v < 3.0:
            return "Saturation contrast is weak"
        if v >= 15.0:
            return "Background is too flashy"
        return "Color balance"

    if name == "水平方向の位置" and v is not None:
        if v < 0.25:
            return "Shoes are too far left"
        if v < 0.50:
            return "Shoes are slightly left"
        if v >= 0.75:
            return "Shoes are too far right"
        return "Horizontal position balance"

    if name == "垂直方向の位置" and v is not None:
        if v < 0.20:
            return "Shoes are too high"
        if v >= 0.80:
            return "Shoes are too low"
        if v >= 0.50:
            return "Shoes are slightly low"
        return "Vertical position balance"

    if name == "中心からの距離" and v is not None:
        if v >= 0.50:
            return "Shoes are too close to the edge"
        if v >= 0.25:
            return "Shoes are slightly off-center"
        return "Center position balance"

    return str(name)


def _truncate_action(text: str, max_len: int = 36) -> str:
    """Trim to a single UI line (add … if too long)"""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    return t if len(t) <= max_len else t[: max_len - 1] + "…"


def _fixed_action_for_feature(
    fname: str,
    raw_v: float,
    shoes_top1: str | None = None,
) -> str:
    """
    Return a one-line UI action based on feature name and value.
    """
    name = str(fname)

    r = _parse_bg_occupancy_rank(name)
    if r == 1:
        return _truncate_action("Use multiple tones in the background")
    if r in (2, 3):
        return _truncate_action("Use multiple tones in the background")

    if _parse_bg_image_color_rank(name) in (1, 2, 3):
        return _truncate_action("Adjust background color to highlight the shoes")

    try:
        v_bin = int(round(float(raw_v)))
    except Exception:
        v_bin = 0

    if name.startswith("水平角度_"):
        return _truncate_action("Rotate the camera 90° clockwise and retake")

    if name.startswith("垂直角度_"):
        return _truncate_action("Retake from a 45° upward angle")

    if name == "角度_その他":
        return _truncate_action("Use 45°/90° horizontal and 45° vertical angles")

    try:
        v_bin = int(round(float(raw_v)))
    except Exception:
        v_bin = 0

    if name == "靴の箱の有無":
        return _truncate_action(
            "Remove the box and focus on the shoes"
            if v_bin == 1
            else "Include accessories (box/tags) neatly"
        )

    if name == "類似色フラグ":
        return _truncate_action(
            "Use a background color different from the shoes"
            if v_bin == 1
            else "Match the background color for consistency"
        )

    if name == "補色フラグ":
        return _truncate_action(
            "Lower background saturation"
            if v_bin == 1
            else "Add slight color contrast"
        )

    if name in ("背景有彩_靴有彩", "背景有彩_靴無彩", "背景無彩_靴有彩", "背景無彩_靴無彩"):
        return _truncate_action("Keep background subtle to highlight the shoes")

    if name in ("背景色温度_温", "背景色温度_中", "背景色温度_寒"):
        if name == "背景色温度_温":
            return _truncate_action(
                "Reduce warm tones"
                if v_bin == 1
                else "Add warmer tones"
            )
        if name == "背景色温度_寒":
            return _truncate_action(
                "Reduce cool tones"
                if v_bin == 1
                else "Add cooler tones"
            )
        return _truncate_action("Use a neutral background (white/light gray)")

    def _fv() -> float | None:
        try:
            return float(raw_v)
        except Exception:
            return None

    v = _fv()

    if name == "靴の占有率" and v is not None:
        if v < 0.25:
            return _truncate_action("Move closer so shoes fill about 60%")
        if v >= 0.55:
            return _truncate_action("Move back to include the full shoes")
        return _truncate_action("Keep shoe size centered and stable")

    if name == "背景平均明度(L値)" and v is not None:
        if v < 40.0:
            return _truncate_action("Increase lighting and exposure")
        if v >= 80.0:
            return _truncate_action("Lower exposure to avoid overexposure")
        return _truncate_action("Balance background brightness")

    if name == "背景の彩度半径C" and v is not None:
        if v < 5.0:
            return _truncate_action("Add slight color to the background")
        if v >= 50.0:
            return _truncate_action("Lower background saturation")
        if v >= 25.0:
            return _truncate_action("Slightly reduce background saturation")
        return _truncate_action("Keep background color subtle")

    if name == "明度コントラスト(背景-靴)" and v is not None:
        if v < 0.0:
            return _truncate_action("Brighten the background")
        if v < 5.0:
            return _truncate_action("Reduce shadows and increase contrast")
        if v >= 12.0:
            return _truncate_action("Slightly darken the background")
        return _truncate_action("Balance brightness contrast")

    if name == "彩度コントラスト(背景-靴)" and v is not None:
        if v < 3.0:
            return _truncate_action("Reduce background color intensity")
        if v >= 15.0:
            return _truncate_action("Lower background saturation")
        return _truncate_action("Balance color intensity")

    if name == "水平方向の位置" and v is not None:
        if v < 0.25:
            return _truncate_action("Center the shoes horizontally")
        if v >= 0.75:
            return _truncate_action("Center the shoes horizontally")
        return _truncate_action("Place slightly right for better composition")

    if name == "垂直方向の位置" and v is not None:
        if v < 0.20:
            return _truncate_action("Center the shoes vertically")
        if v >= 0.80:
            return _truncate_action("Center the shoes vertically")
        return _truncate_action("Adjust vertical position toward center")

    if name == "中心からの距離" and v is not None:
        if v >= 0.25:
            return _truncate_action("Move the shoes closer to the center")
        return _truncate_action("Keep the shoes near the center")

    return _truncate_action("Simplify background, lighting, and composition")


# ================== 共通関数 ==================

@st.cache_resource(show_spinner=False)
def _load_resources():
    """学習済みモデル類の読み込み（キャッシュ）"""
    angle_model = keras.saving.load_model(str(angle_mod.MODEL_PATH), compile=False)
    angle_labels = angle_mod.load_classes(Path(angle_mod.CLASSES_PATH))

    box_model = keras.saving.load_model(
        str(box_mod.MODEL_PATH),
        custom_objects={"preprocess_input": vgg16_pre},
        compile=False,
        safe_mode=False,
    )
    box_labels = box_mod.load_classes(Path(box_mod.CLASSES_PATH))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo_weights_path = resolve_resource_path(
        "best.pt",
        "last.pt",
        extra_candidates=(
            DETECT_DIR / "Yolo11n-shoesdetection-20250708-135858" / "weights" / "last.pt",
            DETECT_DIR / "Yolo11n-shoesdetection-20250708-135858" / "weights" / "best.pt",
        ),
    )
    sam_checkpoint_path = resolve_resource_path("sam_vit_l_0b3195.pth", env_path=SAM_CHECKPOINT_PATH)

    models_bundle = load_color_models(
        yolo_weights_path=str(yolo_weights_path),
        sam_checkpoint_path=str(sam_checkpoint_path),
        sam_model_type="vit_l",
        device=device,
    )

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(resolve_resource_path("xgb_2050_model.json")))

    return angle_model, angle_labels, box_model, box_labels, models_bundle, xgb_model

def get_base64_image(path: str) -> str | None:
    try:
        return base64.b64encode(Path(path).read_bytes()).decode()
    except FileNotFoundError:
        return None

def make_square_centered(
    img: Image.Image,
    size: int = 300,
    fill_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """画像をアスペクト比維持でリサイズしつつ、正方形キャンバス中央に配置"""
    img = img.convert("RGB")
    w, h = img.size
    if w == 0 or h == 0:
        return Image.new("RGB", (size, size), fill_color)

    scale = min(size / w, size / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), fill_color)

    offset_x = (size - new_w) // 2
    offset_y = (size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))

    return canvas

def extract_shoes_lab_from_analysis_result(
    result: Optional[Dict[str, Any]],
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[str]]:
    """
    shoes_background_color_extraction.analyse_one_image() の結果 dict から
    - 靴トップ1色の Lab (L, a, b)
    - 靴トップ1の色名 (Level-1 名)
    を安全に取り出すヘルパー
    """
    if not isinstance(result, dict):
        return None, None, None, None

    lab_val = result.get("shoes_top1_lab")
    shoes_name = result.get("shoes_top1")

    L = a = b = None
    if isinstance(lab_val, (list, tuple)) and len(lab_val) == 3:
        try:
            L = float(lab_val[0])
            a = float(lab_val[1])
            b = float(lab_val[2])
        except (TypeError, ValueError):
            L = a = b = None

    if not isinstance(shoes_name, str):
        shoes_name = None

    return L, a, b, shoes_name

from PIL import Image, ImageOps

# ★変更：解析用コピーは「analysis_images」へ保存する
def make_analysis_copy(
    src: Path,
    dst_dir: Path,
    base_stem: str,
    max_side: int = 480
) -> Path:
    img = Image.open(src)
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = max(w, h)
    if s > max_side:
        scale = max_side / s
        new = (int(w * scale), int(h * scale))
        img = img.resize(new, Image.LANCZOS)

    dst = dst_dir / f"{base_stem}_analysis_{max_side}.jpg"
    img.save(dst, format="JPEG", quality=80)
    return dst

def build_bad_items_from_shap(
    X_all: pd.DataFrame,
    shap_values: shap._explanation.Explanation,
    top_k: int = 3,
    dedupe: bool = True,
) -> list[Dict[str, float]]:
    """
    SHAP結果からマイナス寄与の上位top_k要素を構造化して返す。
    dedupe=True のとき、同種特徴（角度/背景系など）の重複を避けて次点を繰り上げる。
    """
    vals = shap_values[0].values
    feature_names = list(X_all.columns)
    x_vals_0 = X_all.iloc[0].values

    bad_indices = np.argsort(vals)  # 最もマイナスが大きい順に見る（昇順）
    bad_items: list[Dict[str, float]] = []

    seen_groups: set[str] = set()

    for idx in bad_indices:
        if vals[idx] >= 0:
            continue

        fname = feature_names[idx]
        xval = float(x_vals_0[idx])

        if dedupe:
            g = _dedupe_group_key(fname)
            if g is not None and g in seen_groups:
                # 同じ種類の特徴は2回目以降スキップ
                continue
            if g is not None:
                seen_groups.add(g)

        bad_items.append(
            {
                "name": fname,
                "value": xval,
                "shap": float(vals[idx]),
            }
        )

        if len(bad_items) == top_k:
            break

    return bad_items

def build_final_prompt(
    bad_items: list[Dict[str, float]],
    brand: str | None,
    shoes_top1: str | None = None,
    shoes_lab: Optional[Tuple[float, float, float]] = None,
) -> str:
    """最終プロンプト文字列を生成"""
    initial_prompt = "# 全体として明るい画像とすることを前提に，以下の指示に従って画像編集を行ってください．"
    brand = (brand or "").strip()
    shoes_top1 = (shoes_top1 or "").strip() or None

    rule_prompt = ""
    if bad_items:
        try:
            rule_prompt = build_prompt_from_bad_items(
                bad_items=bad_items,
                top_k=None,
                shoes_top1=shoes_top1,
            )
        except Exception as e:
            print(f"Warning: build_prompt_from_bad_items failed: {e}")
            rule_prompt = ""

    def _fmt_color_spec(label: str, hex_val: Optional[str], r: Any, g: Any, b: Any) -> Optional[str]:
        """HEXとRGBを併記した色指定文を作る（片方欠けてもOK）"""
        if not hex_val and (r is None or g is None or b is None):
            return None

        parts = []
        if isinstance(hex_val, str) and hex_val.strip():
            parts.append(hex_val.strip())

        try:
            if r is not None and g is not None and b is not None:
                r_i, g_i, b_i = int(r), int(g), int(b)
                parts.append(f"RGB({r_i}, {g_i}, {b_i})")
        except Exception:
            pass

        if not parts:
            return None

        return f"{label}: " + " / ".join(parts)

    color_prompt = ""
    # ★ shoes_lab が取れているときだけ配色を提案（Noneのときは呼ばない）
    if brand and brand.lower() != "other" and shoes_lab is not None:
        try:
            color_suggestion = select_colors_for_brand(
                brand=brand,
                shoe_lab=shoes_lab,
                bad_items=bad_items,
                csv_path="brand_colors_df.csv",
                shoe_color_name=shoes_top1,
            )
        except Exception as e:
            print(f"Warning: select_colors_for_brand failed: {e}")
            color_suggestion = None

        if color_suggestion:
            wall_hex = color_suggestion.get("wall_hex")
            floor_hex = color_suggestion.get("floor_hex")
            rug_hex = color_suggestion.get("rug_hex")

            wR, wG, wB = color_suggestion.get("wall_R"), color_suggestion.get("wall_G"), color_suggestion.get("wall_B")
            fR, fG, fB = color_suggestion.get("floor_R"), color_suggestion.get("floor_G"), color_suggestion.get("floor_B")
            rR, rG, rB = color_suggestion.get("rug_R"), color_suggestion.get("rug_G"), color_suggestion.get("rug_B")

            specs = []
            s_wall = _fmt_color_spec("壁の色", wall_hex, wR, wG, wB)
            s_floor = _fmt_color_spec("床の色", floor_hex, fR, fG, fB)
            s_rug = _fmt_color_spec("ラグ/小物の色", rug_hex, rR, rG, rB)

            if s_wall:
                specs.append(s_wall)
            if s_floor:
                specs.append(s_floor)

            if specs:
                color_prompt = (
                    "- 背景の色は，"
                    + "/".join(specs)
                    + "のみ（壁のふちなどを別の色にしない）を使用し，部屋で撮影したような自然な色合いとすること．\n"
                    + "- 色味は実際の部屋にあるような自然な色に調整すること．\n"
                )

            if s_rug:
                color_prompt += (
                    " " + s_rug
                    + "をごく控えめなアクセントとして用いること。"
                )

    if not rule_prompt and not color_prompt:
        base_brand = brand if brand else "このブランド"
        rule_prompt = (
            f"{base_brand}のスニーカー商品ページ向けに、"
            "明るくクリーンな背景、十分な光量、靴全体がわかる自然な角度、"
            "不要な情報を排除した構図で魅力が伝わる写真に整えること。"
        )

    final_prompt = (initial_prompt + color_prompt + " " + rule_prompt).strip()
    return final_prompt


# ================== 背景・タイトル ==================

_background_image_path = resolve_resource_path(
    "system7.jpg",
    extra_candidates=(
        ASSETS_DIR / "system7.jpg",
        Path("system7.jpg"),
    ),
)
_base64_img = get_base64_image(str(_background_image_path))
st.markdown(
    f"""
    <style>
    .stApp {{
        {"background-image: url('data:image/jpeg;base64," + _base64_img + "');" if _base64_img else ""};
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        padding: 2rem 1rem;
        font-family: "Segoe UI", sans-serif;
    }}

    .main-title {{
        font-size: 36px;
        font-weight: 800;
        border-bottom: 3px solid #ccc;
        margin: 0.5rem auto 1.0rem;
        text-align: center;
        color: #2c3e50;
        background-color: {"rgba(255, 255, 255, 0.9)" if _base64_img else "#ffffff"};
        border-radius: 18px;
        padding: 0.5rem 1.4rem;
        max-width: 900px;
    }}

    .layout-wrapper {{
        max-width: 800px;
        margin: 0 auto;
    }}

    .section-label {{
        font-size: 34px;
        font-weight: 700;
        margin-bottom: 0.35rem;
        color: #222;
        text-align:center;
    }}

    .image-title {{
        font-size: 30px;
        font-weight: 700;
        text-align: center;
        margin: 1.5rem 0 0.8rem;
        color: #222;
    }}

    .bad-item-card{{
        background:#FFFFFF;
        border:1px solid #e5e7eb;
        border-radius:14px;
        padding:12px 16px 12px 18px;
        box-shadow:0 2px 6px rgba(17,24,39,.04);
        color:#111827;
        margin-bottom:14px;
        position:relative;
    }}

    .bad-item-card::before{{
        content:"";
        position:absolute; inset:0 auto 0 0;
        width:4px; border-radius:14px 0 0 14px;
        background:#60a5fa;
        opacity:.9;
    }}

    .bad-item-title {{
        font-size: 30px;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }}

    .bad-item-detail {{
        font-size: 28px;
        opacity: 0.95;
    }}
    .bad-item-action {{
        font-size: 26px;
        opacity: 0.92;
        color: #374151;
        line-height: 1.25;
    }}

    .center-button {{
        display: flex;
        justify-content: center;
        margin: 1.5rem 0;
    }}

    .stButton > button {{
        padding: 0.6rem 2rem;
        font-size: 30px;
        font-weight: 600;
        border-radius: 999px;
        border: 1px solid #ddd;
        box-shadow: 0 2px 4px rgba(0,0,0,0.06);
    }}

    .stButton > button:hover {{
        box-shadow: 0 3px 6px rgba(0,0,0,0.08);
    }}

    div[data-testid="stFileUploadDropzone"] {{
        border: none !important;
        background-color: #f5f7fb !important;
        padding: 0.6rem 0.9rem !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        border-radius: 16px;
    }}

    div[data-testid="stFileUploadDropzone"] > div:first-child {{
        display: none !important;
    }}

    div[data-testid="stFileUploadDetails"],
    div[data-testid="stFileUploadFileName"] {{
        display: none !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    "<div class='main-title'>Product Photography Support System</div>",
    unsafe_allow_html=True,
)

# HEIC対応
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

# =========================================================
# ★ 追加：ここで学籍番号が確定していない場合は止める
# =========================================================
st.markdown('<div class="layout-wrapper">', unsafe_allow_html=True)
ensure_student_ready()
STUDENT_ID = st.session_state["student_id"]
STUDENT_DIRS = st.session_state["student_dirs"]

# ================== 初期状態 ==================

BRAND_OPTIONS = [
    "nike", "adidas", "asics", "onitsuka_tiger", "converse",
    "salomon", "new_balance", "vans", "puma", "reebok", "other",
]

if "analysis_image_path" not in st.session_state:
    st.session_state["analysis_image_path"] = None
if "brand_for_color_suggestion" not in st.session_state:
    st.session_state["brand_for_color_suggestion"] = "nike"
if "custom_brand_name" not in st.session_state:
    st.session_state["custom_brand_name"] = ""
if "uploaded_image_path" not in st.session_state:
    st.session_state["uploaded_image_path"] = None
if "uploaded_file_id" not in st.session_state:
    st.session_state["uploaded_file_id"] = None
if "analysis_done" not in st.session_state:
    st.session_state["analysis_done"] = False
if "bad_items" not in st.session_state:
    st.session_state["bad_items"] = []
if "shap_data" not in st.session_state:
    st.session_state["shap_data"] = None
if "generation_done" not in st.session_state:
    st.session_state["generation_done"] = False
if "generated_image_path" not in st.session_state:
    st.session_state["generated_image_path"] = None
if "final_prompt" not in st.session_state:
    st.session_state["final_prompt"] = ""

# ★ 追加：靴トップ1色の Lab / 色名を保持する state
if "shoes_L" not in st.session_state:
    st.session_state["shoes_L"] = None
if "shoes_a" not in st.session_state:
    st.session_state["shoes_a"] = None
if "shoes_b" not in st.session_state:
    st.session_state["shoes_b"] = None
if "shoes_top1_name" not in st.session_state:
    st.session_state["shoes_top1_name"] = None

# ★変更：SAVE_DIR は「学籍番号/input_images」へ
SAVE_DIR = STUDENT_DIRS["input"]
SAVE_DIR.mkdir(exist_ok=True)

# ================== レイアウト ==================

# ブランド選択（見出しを大きく表示）
st.markdown(
    "<div class='section-label'>Select a Brand</div>",
    unsafe_allow_html=True,
)

selected_brand = st.selectbox(
    "ブランドを選択してください",
    options=BRAND_OPTIONS,
    index=BRAND_OPTIONS.index(
        st.session_state["brand_for_color_suggestion"]
    ) if st.session_state["brand_for_color_suggestion"] in BRAND_OPTIONS else 0,
    key="brand_select_box",
    label_visibility="collapsed",
)

if selected_brand == "other":
    custom = st.text_input(
        "ブランド名を入力してください",
        value=st.session_state.get("custom_brand_name", ""),
        key="custom_brand_input",
    ).strip()
    if custom:
        st.session_state["custom_brand_name"] = custom
        effective_brand = custom
    else:
        effective_brand = ""
else:
    effective_brand = selected_brand

st.session_state["brand_for_color_suggestion"] = effective_brand or "nike"

st.markdown("---")

# ① 画像アップロード
st.markdown(
    "<div class='section-label'>Upload a Product Image</div>",
    unsafe_allow_html=True,
)
uploaded_file = st.file_uploader(
    "Upload a Product Image",
    type=["jpg", "jpeg", "png", "heic"],
    accept_multiple_files=False,
    key="upload_main",
    label_visibility="collapsed"
)

if uploaded_file is not None:
    # ファイルIDで変更を検知
    buf = uploaded_file.getbuffer()
    current_file_id = f"{uploaded_file.name}_{hashlib.sha1(buf.tobytes()).hexdigest()}_{len(buf)}"

    # 新しいファイルがアップロードされた場合のみ処理
    if st.session_state.get("uploaded_file_id") != current_file_id:
        # ★ 追加：学籍番号連番を採番して保存名を決める
        st.session_state["upload_seq"] += 1
        seq = int(st.session_state["upload_seq"])
        st.session_state["current_upload_seq"] = seq

        suffix = Path(uploaded_file.name).suffix.lower()
        # ★ 追加：アップロード時点のブランドをファイル名に固定
        raw_brand = effective_brand if selected_brand == "other" else selected_brand
        if not raw_brand:
            raw_brand = "other"
        brand_token = sanitize_brand_token(raw_brand)

        base_stem = f"{STUDENT_ID}-{seq}_{brand_token}"
        st.session_state["current_upload_basestem"] = base_stem

        raw_path = SAVE_DIR / f"{base_stem}{suffix}"

        with open(raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            img = Image.open(raw_path)
            img = ImageOps.exif_transpose(img)
        except Exception as e:
            st.error(f"画像の読み込みに失敗しました: {e}")
            raw_path.unlink(missing_ok=True)
            img = None

        if img is not None:
            if suffix == ".heic":
                converted = SAVE_DIR / f"{base_stem}.jpg"
                try:
                    img.convert("RGB").save(converted, format="JPEG", quality=92, subsampling=1)
                    raw_path.unlink(missing_ok=True)
                    st.session_state["uploaded_image_path"] = str(converted)
                except Exception as e:
                    st.error(f"HEICの変換に失敗しました: {e}")
            else:
                # jpg/jpeg/png を保存（ファイル名は学籍番号-連番に統一済み）
                try:
                    if suffix in (".jpg", ".jpeg"):
                        img.convert("RGB").save(raw_path, format="JPEG", quality=92, subsampling=1)
                    else:
                        img.save(raw_path)
                    st.session_state["uploaded_image_path"] = str(raw_path)
                except Exception as e:
                    st.warning(f"保存処理で警告: {e}")

            # 新しい画像なので状態をリセット
            st.session_state["uploaded_file_id"] = current_file_id
            st.session_state["analysis_done"] = False
            st.session_state["generation_done"] = False
            st.session_state["bad_items"] = []
            st.session_state["generated_image_path"] = None
            st.session_state["shoes_L"] = None
            st.session_state["shoes_a"] = None
            st.session_state["shoes_b"] = None
            st.session_state["shoes_top1_name"] = None


# 入力画像の表示
if st.session_state["uploaded_image_path"]:
    st.markdown("<div class='image-title'>Input Image</div>", unsafe_allow_html=True)

    uploaded_path = Path(st.session_state["uploaded_image_path"])
    display_img = make_square_centered(Image.open(uploaded_path), size=400)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(display_img, width="stretch")

    # 解析ボタン（画像の真下・中央に配置）
    col_btn1, col_btn2, col_btn3 = st.columns([1.5, 1, 1])
    with col_btn2:
        analyze_button = st.button("Analysis", key="btn_analyze")

    if analyze_button:
        import time
        t0 = time.perf_counter()
        with st.spinner("Analysis a image..."):
            try:
                (
                    angle_model,
                    angle_labels,
                    box_model,
                    box_labels,
                    models_bundle,
                    xgb_model,
                ) = _load_resources()
                # ★変更：解析用画像は analysis_images に保存
                seq = st.session_state.get("current_upload_seq")
                if seq is None:
                    seq = st.session_state.get("upload_seq", 0)
                base_stem = st.session_state.get("current_upload_basestem") or f"{STUDENT_ID}-{seq}"

                analysis_path = make_analysis_copy(
                    src=uploaded_path,
                    dst_dir=STUDENT_DIRS["analysis"],
                    base_stem=base_stem,
                    max_side=480
                )

                st.session_state["analysis_image_path"] = str(analysis_path)
                df_angle = angle_features_from_image_fixed12(
                    img_path=analysis_path,
                    angle_model=angle_model,
                    class_labels=angle_labels,
                    predict_fn=angle_mod.predict_image,
                )
                df_box = box_mod.box_feature_from_image(
                    image_path=str(analysis_path),
                    model=box_model,
                    classes=box_labels,
                    as_binary=True,
                )

                df_colorlayout = build_color_layout_df(
                    image_path=analysis_path,
                    models_bundle=models_bundle,
                    conf_thresh=0.20,
                    iou_thresh=0.60,
                    k_for_level1=5,
                    k_for_lab_peaks=3,
                    quantize_step=2,
                )
                shoes_analysis = color_mod.analyse_one_image(
                    img_path=str(analysis_path),
                    models=models_bundle,
                    conf_thresh=0.20,
                    iou_thresh=0.60,
                    k_for_level1=5,
                    k_for_lab_peaks=3,
                    quantize_step=2,
                    unique_cap=800_000,
                    random_state=42,
                )
                shoes_L, shoes_a, shoes_b, shoes_top1_name = extract_shoes_lab_from_analysis_result(
                    shoes_analysis
                )
                st.session_state["shoes_L"] = shoes_L
                st.session_state["shoes_a"] = shoes_a
                st.session_state["shoes_b"] = shoes_b
                st.session_state["shoes_top1_name"] = shoes_top1_name

                df_all = pd.concat([df_angle, df_box, df_colorlayout], axis=1)
                X_all = build_X_for_xgb(df_all, xgb_model)

                bg_path = resolve_resource_path(
                    "system_mercari_2050_data.csv",
                    env_path=MERCARI_BG_CSV_PATH,
                )
                if bg_path.exists():
                    try:
                        df_bg = pd.read_csv(bg_path)
                        X_bg = build_X_for_xgb(df_bg, xgb_model)
                    except Exception:
                        X_bg = X_all.copy()
                else:
                    X_bg = X_all.copy()

                if len(X_bg) > 200:
                    X_bg = X_bg.sample(200, random_state=42)

                def f_proba(data: np.ndarray) -> np.ndarray:
                    df_tmp = pd.DataFrame(data, columns=X_bg.columns)
                    return xgb_model.predict_proba(df_tmp)[:, 1]

                explainer = shap.Explainer(f_proba, X_bg, algorithm="auto")
                shap_values = explainer(X_all)

                bad_items = build_bad_items_from_shap(X_all, shap_values, top_k=3)

                st.session_state.update(
                    bad_items=bad_items,
                    shap_data=(X_all, shap_values),
                    analysis_done=True,
                )

            except Exception as e:
                st.error(f"解析に失敗しました: {e}")
                import traceback
                st.error(traceback.format_exc())

    if st.session_state["analysis_done"]:
        st.markdown("---")
        st.markdown("<h3 style='text-align: center; margin: 1.5rem 0;'>Low-Sales Factors</h3>", unsafe_allow_html=True)

        bad_items = st.session_state["bad_items"]

        # 特徴名の日本語マッピング（必要に応じて拡張）
        feature_name_map = {
            "angle_": "撮影角度",
            "box_": "箱の配置",
            "color_": "色配置",
            "brightness": "明るさ",
            "contrast": "コントラスト",
        }

        shoes_top1_name = st.session_state.get("shoes_top1_name")

        for item in bad_items:
            feature = item["name"]
            print(feature)
            value = item["value"]
            shap_val = item["shap"]

            display_category = None
            for key, val in feature_name_map.items():
                if key in feature:
                    display_category = f"{val}関連"
                    break

            headline = _fixed_headline_for_feature(feature, value, shoes_top1_name)
            headline = translate_colors_in_text(headline)

            action = _fixed_action_for_feature(feature, value, shoes_top1_name)
            action = translate_colors_in_text(action)

            st.markdown(
                f"""
                <div class='bad-item-card'>
                    <div class='bad-item-title'>{headline}</div>
                    <div class='bad-item-action'>Improvement：{action}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ③ 改善画像生成ボタン（中央に配置）
        col_g1, col_g2, col_g3 = st.columns([1, 1, 1])
        with col_g2:
            generate_button = st.button("Generate Improved Image Examples", key="btn_generate")

        if generate_button:
            api_key = OPENAI_API_KEY
            if not api_key:
                st.error("OPENAI_API_KEY が環境変数に設定されていません。")
            else:
                with st.spinner("Generating a Improved Images..."):
                    try:
                        analysis_path = st.session_state.get("analysis_image_path")
                        img_path = Path(analysis_path)  # ← Path化
                        brand = st.session_state.get("brand_for_color_suggestion", "")

                        shoes_L = st.session_state.get("shoes_L")
                        shoes_a = st.session_state.get("shoes_a")
                        shoes_b = st.session_state.get("shoes_b")
                        shoes_top1_name = st.session_state.get("shoes_top1_name")
                        shoes_lab = None
                        if (shoes_L is not None) and (shoes_a is not None) and (shoes_b is not None):
                            shoes_lab = (float(shoes_L), float(shoes_a), float(shoes_b))

                        print(f'shoes_L:{shoes_L}, shoes_a: {shoes_a}, shoes_b: {shoes_b}')
                        print(f"DEBUG: bad_items count = {len(bad_items)}")
                        for i, item in enumerate(bad_items):
                            print(f"  Item {i+1}: {item['name']} (SHAP: {item['shap']:.4f})")

                        final_prompt = build_final_prompt(
                            bad_items=bad_items,
                            brand=brand,
                            shoes_top1=shoes_top1_name,
                            shoes_lab=shoes_lab,
                        )

                        print(shoes_top1_name)
                        print(f"DEBUG: Generated prompt length = {len(final_prompt)}")
                        print(f"DEBUG: Prompt = {final_prompt}")

                        client = OpenAI(api_key=api_key)
                        with open(img_path, "rb") as f:
                            result = client.images.edit(
                                model=OPENAI_IMAGE_MODEL,
                                image=f,
                                prompt=final_prompt,
                                size="1024x1024",
                                quality="medium",
                                n=1,
                                output_format="png",
                            )

                        b64 = result.data[0].b64_json
                        gen_img = Image.open(io.BytesIO(base64.b64decode(b64)))

                        # ★変更：生成画像は generated_images に保存
                        st.session_state["gen_seq"] += 1
                        gseq = int(st.session_state["gen_seq"])
                        seq = st.session_state.get("current_upload_seq")
                        if seq is None:
                            seq = st.session_state.get("upload_seq", 0)
                        base_stem = st.session_state.get("current_upload_basestem") or f"{STUDENT_ID}-{seq}"
                        gen_name = f"{base_stem}_gen-{gseq}.png"
                        gen_path = STUDENT_DIRS["generated"] / gen_name
                        gen_img.convert("RGB").save(gen_path, format="PNG", optimize=True)

                        st.session_state.update(
                            generated_image_path=str(gen_path),
                            final_prompt=final_prompt,
                            generation_done=True,
                        )

                    except Exception as e:
                        st.error(f"画像生成に失敗しました: {e}")
                        import traceback
                        st.error(traceback.format_exc())

    # ③ 生成画像の表示
    if st.session_state["generation_done"]:
        st.markdown("---")
        st.markdown("<div class='image-title'>Improved Images</div>", unsafe_allow_html=True)

        gen_path = Path(st.session_state["generated_image_path"])
        display_gen_img = make_square_centered(Image.open(gen_path), size=400)

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(display_gen_img, width="stretch")

st.markdown("</div>", unsafe_allow_html=True)
