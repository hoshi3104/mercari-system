# 各ライブラリのインポート
from __future__ import annotations

# 標準ライブラリ
import base64
from datetime import datetime
import hashlib
import io
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# 外部ライブラリ
import keras
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch
import xgboost as xgb
from PIL import Image, ImageOps
from keras.applications.vgg16 import preprocess_input as vgg16_pre
from openai import OpenAI

# ローカルモジュール
import shoes_angle_detection as angle_mod
import shoes_background_color_extraction as color_mod
import shoes_box_detection as box_mod
from angle_features import angle_features_from_image_fixed12
from color_layout_features import build_color_layout_df, build_X_for_xgb
from color_scheme_selector import select_colors_for_brand
from feedback_texts import (
    dedupe_group_key as _dedupe_group_key,
    fixed_action_for_feature as _fixed_action_for_feature,
    fixed_headline_for_feature as _fixed_headline_for_feature,
    translate_colors_in_text,
)
from image_ui_helpers import get_base64_image, render_square_image_card_from_path
from prompt_rules import build_prompt_from_bad_items
from settings import (
    DETECT_DIR,
    MERCARI_SAVE_DIR,
    MODEL_SEARCH_DIRS,
    OPENAI_API_KEY,
    OPENAI_IMAGE_MODEL,
    SAM_CHECKPOINT_PATH,
    YOLO_WEIGHTS_PATH,
    resolve_resource_path,
)
from shoes_background_color_extraction import load_models as load_color_models

# 実行時の基本設定
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", message=".*reset_default_graph.*")
warnings.filterwarnings("ignore", message=".*tf.placeholder is deprecated.*")
st.set_page_config(layout="wide")

# このファイルの位置を基準に各種パスを解決する
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
DATA_DIR = PROJECT_ROOT


#############################
   #　　　関数の定義     #
#############################

# 保存先のベースディレクトリを環境に応じて決める
def _get_base_save_dir() -> Path:
    """
    入力：なし
    出力：画像や生成物の保存先ディレクトリ(Path型)
    入力，出力の具体例：`MERCARI_SAVE_DIR` が設定されていればそのパスを、未設定なら `PROJECT_ROOT / "system-images"` を返す。
    補足：環境変数の読み取り自体は `settings.py` 側で行う。
    """
    if MERCARI_SAVE_DIR:
        return Path(MERCARI_SAVE_DIR)
    # デフォルトではプロジェクト直下の system-images を使う
    return PROJECT_ROOT / "system-images"

# モデルや CSV などの参照先を候補順に探索して返す
def _get_model_path(filename: str) -> Path:
    """
    入力：filename(str型)
    出力：見つかったモデル/データファイルのパス(Path型)
    入力，出力の具体例：`"xgb_2050_model.json"` を渡すと、`settings.py` で読み込んだ探索先と `PROJECT_ROOT / "data"` 配下を順に探し、最初に見つかった `Path(...)` を返す。
    補足：見つからない場合は `Path(filename)` をそのまま返す。
    """
    name = Path(filename).name
    candidates: list[Path] = []
    # 設定モジュールで読み込んだ探索先を優先する
    for model_dir in MODEL_SEARCH_DIRS:
        candidates.append(model_dir / name)

    # プロジェクト内の標準配置だけを探索する
    candidates.extend(
        [PROJECT_ROOT / "data" / "csv" / name, PROJECT_ROOT / "data" / "models" / name,]
        )
    for c in candidates:
        try:
            if c.exists():
                return c
        except Exception:
            # パス検査で何か起きても次の候補へ進む
            continue

    return Path(filename)

# 実行環境に応じて推論デバイスを選ぶ
def _get_device() -> str:
    """
    入力：なし
    出力：推論に使うデバイス名(str型)
    入力, 出力の具体例：CUDA が使える環境では `"cuda"`、Mac の MPS が使える環境では `"mps"`、それ以外では `"cpu"` を返す。
    """
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"  # Mac GPU 対応
    else:
        return "cpu"

# 画像保存先のルートを作成しておく
BASE_SAVE_DIR = _get_base_save_dir()
BASE_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ブランド名を保存や識別に使いやすいトークンへ変換する
def sanitize_brand_token(brand: str) -> str:
    """
    入力：brand(str型)
    出力：小文字・安全文字ベースに整えたブランドトークン(str型)
    入力，出力の具体例：`"New Balance"` を渡すと `"new_balance"` を返す。
    補足：整形結果が空なら `"other"` を返す。
    """
    b = (brand or "").strip().lower().replace(" ", "_")
    b = re.sub(r"[^0-9A-Za-z_\-]+", "_", b)
    b = b.strip("_")
    return b if b else "other"

# 共通の保存先ディレクトリ群をまとめて初期化する
def init_storage_dirs() -> Dict[str, Path]:
    """
    入力：なし
    出力：保存先ディレクトリ群を表す辞書(Dict[str, Path]型)
    入力，出力の具体例：`root`、`input`、`analysis`、`generated` をキーに持つ Path 辞書を返す。
    """
    root = BASE_SAVE_DIR
    input_dir = root / "input_images"
    analysis_dir = root / "analysis_images"
    gen_dir = root / "generated_images"
    input_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)
    return {"root": root, "input": input_dir, "analysis": analysis_dir, "generated": gen_dir}

# 保存用のベースファイル名を日時と連番から組み立てる
def build_upload_basestem(seq: int, brand: str) -> str:
    """
    入力：seq(int型), brand(str型)
    出力：保存用のベースファイル名(str型)
    入力，出力の具体例：`seq=3, brand="nike"` を渡すと `"20260326_104530_3_nike"` のような文字列を返す。
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    brand_token = sanitize_brand_token(brand)
    return f"{timestamp}_{seq}_{brand_token}"

# 現在のアップロードに対応する保存用ベース名を取得する
def get_current_upload_basestem() -> str:
    """
    入力：なし
    出力：現在のアップロードに対応する保存用ベースファイル名(str型)
    入力，出力の具体例：現在のアップロード情報があればその値を返し、未設定なら連番とブランド名から新たに組み立てた文字列を返す。
    """
    seq = st.session_state.get("current_upload_seq")
    if seq is None:
        seq = st.session_state.get("upload_seq", 0)
    fallback_brand = st.session_state.get("brand_for_color_suggestion", "other")
    return st.session_state.get("current_upload_basestem") or build_upload_basestem(seq, fallback_brand)

# Streamlit の保存関連セッション状態を初期化する
def ensure_storage_ready() -> None:
    """
    入力：なし
    出力：なし(None型)
    入力，出力の具体例：初回アクセス時に `st.session_state["storage_dirs"]` や連番管理用の値を初期化する。
    """
    if "storage_dirs" not in st.session_state:
        st.session_state["storage_dirs"] = init_storage_dirs()

    if "upload_seq" not in st.session_state:
        st.session_state["upload_seq"] = 0
    if "gen_seq" not in st.session_state:
        st.session_state["gen_seq"] = 0
    if "current_upload_seq" not in st.session_state:
        st.session_state["current_upload_seq"] = None
    if "current_upload_basestem" not in st.session_state:
        st.session_state["current_upload_basestem"] = None

# Streamlit の画面状態と解析結果の初期値をまとめて設定する
def init_app_state() -> None:
    """
    入力：なし
    出力：なし(None型)
    入力，出力の具体例：初回アクセス時に画像パス、ブランド名、解析結果、生成結果の初期値を `st.session_state` に設定する。
    """
    defaults = {
        "analysis_image_path": None,
        "brand_for_color_suggestion": "nike",
        "custom_brand_name": "",
        "uploaded_image_path": None,
        "uploaded_file_id": None,
        "analysis_done": False,
        "bad_items": [],
        "generation_done": False,
        "generated_image_path": None,
        "final_prompt": "",
        "shoes_L": None,
        "shoes_a": None,
        "shoes_b": None,
        "shoes_top1_name": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# ================== 共通関数 ==================

# 宣言パスが無効なときにプロジェクト内候補へフォールバックする
def _resolve_resource_path(path_like: str | Path) -> Path:
    """
    入力：path_like(str型またはPath型)
    出力：存在する可能性が高いリソースパス(Path型)
    入力，出力の具体例：宣言済みのモデルパスが存在しない場合は、同名ファイルを `_get_model_path()` で探索した結果を返す。
    """
    resource_path = Path(path_like)
    if resource_path.exists():
        return resource_path
    return _get_model_path(resource_path.name)

# 角度分類モデルとラベルを読み込む
def _load_angle_resources() -> tuple[Any, Any]:
    """
    入力：なし
    出力：角度分類モデルとラベルのタプル(tuple[Any, Any]型)
    入力，出力の具体例：`angle_mod.MODEL_PATH` と `angle_mod.CLASSES_PATH` を解決し、モデル本体とクラス一覧を返す。
    """
    angle_model_path = _resolve_resource_path(angle_mod.MODEL_PATH)
    angle_model = keras.saving.load_model(str(angle_model_path), compile=False)

    classes_path = _resolve_resource_path(angle_mod.CLASSES_PATH)
    angle_labels = angle_mod.load_classes(Path(classes_path))
    return angle_model, angle_labels

# 箱検出モデルとラベルを読み込む
def _load_box_resources() -> tuple[Any, Any]:
    """
    入力：なし
    出力：箱検出モデルとラベルのタプル(tuple[Any, Any]型)
    入力，出力の具体例：`box_mod.MODEL_PATH` と `box_mod.CLASSES_PATH` を解決し、モデル本体とクラス一覧を返す。
    """
    box_model_path = _resolve_resource_path(box_mod.MODEL_PATH)
    box_model = keras.saving.load_model(
        str(box_model_path),
        custom_objects={"preprocess_input": vgg16_pre},
        compile=False,
        safe_mode=False,
    )

    box_classes_path = _resolve_resource_path(box_mod.CLASSES_PATH)
    box_labels = box_mod.load_classes(Path(box_classes_path))
    return box_model, box_labels

# YOLO 重みファイルのパスを環境変数または既定候補から決める
def _get_yolo_weights_path() -> Path:
    """
    入力：なし
    出力：YOLO 重みファイルのパス(Path型)
    入力，出力の具体例：環境変数 `YOLO_WEIGHTS_PATH` があればその値を、なければ `detect/.../last.pt` の既定候補を返す。
    """
    if YOLO_WEIGHTS_PATH:
        return Path(YOLO_WEIGHTS_PATH)

    candidates = [
        DETECT_DIR,
        PROJECT_ROOT / "detect",
        SCRIPT_DIR / "detect",
    ]
    weights_rel = Path("Yolo11n-shoesdetection-20250708-135858") / "weights" / "last.pt"
    for base in candidates:
        candidate_path = base / weights_rel
        if candidate_path.exists():
            return candidate_path
    return candidates[0] / weights_rel

# 背景色抽出に必要なモデル群を読み込む
def _load_color_resources() -> Any:
    """
    入力：なし
    出力：背景色抽出用モデル群(Any型)
    入力，出力の具体例：YOLO、SAM などの依存モデルを読み込み、`load_color_models()` の戻り値を返す。
    """
    device = _get_device()

    yolo_path = _get_yolo_weights_path()
    if not yolo_path.exists():
        yolo_path = _get_model_path(yolo_path.name)

    return load_color_models(
        yolo_weights_path=str(yolo_path),
        sam_checkpoint_path=str(resolve_resource_path("sam_vit_l_0b3195.pth", env_path=SAM_CHECKPOINT_PATH)),
        sam_model_type="vit_l",
        device=device,
    )

# XGBoost モデルを読み込む
def _load_xgb_model() -> xgb.XGBClassifier:
    """
    入力：なし
    出力：学習済み XGBoost モデル(XGBClassifier型)
    入力，出力の具体例：`xgb_2050_model.json` を読み込み済みの `xgb.XGBClassifier()` を返す。
    """
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(_get_model_path("xgb_2050_model.json")))
    return xgb_model

@st.cache_resource(show_spinner=False)
def _load_resources():
    """
    入力：なし
    出力：解析に必要な各種モデル・ラベルのタプル(tuple型)
    入力，出力の具体例：角度分類モデル、箱検出モデル、背景色抽出モデル群、XGBoost モデルをまとめて返す。
    """
    angle_model, angle_labels = _load_angle_resources()
    box_model, box_labels = _load_box_resources()
    models_bundle = _load_color_resources()
    xgb_model = _load_xgb_model()
    return angle_model, angle_labels, box_model, box_labels, models_bundle, xgb_model


# ★HTMLで“同じ見た目サイズ”に描画する（列幅/環境差でズレにくい）

# =========================================================
# ★ 追加：ボタンを「必ず中央」に置くヘルパー
# =========================================================
def centered_button(label: str, key: str, *, disabled: bool = False, shift_right: float = 0.0) -> bool:
    """
    物理的にカラムで位置決めすることで、環境差に強く中央寄せしつつ、
    shift_right を指定すると少しだけ右（または左）にずらせる。
      - shift_right > 0 : 右にずらす
      - shift_right < 0 : 左にずらす
    推奨: 0.03〜0.10（だいたい数px〜十数px相当）
    """
    try:
        s = float(shift_right)
    except Exception:
        s = 0.0

    # 極端に崩れないようにクランプ
    s = max(min(s, 0.45), -0.45)

    left = 1.0 + s
    mid = 1.0
    right = 1.0 - s

    c1, c2, c3 = st.columns([left, mid, right])
    with c2:
        return st.button(label, key=key, disabled=disabled)


def extract_shoes_lab_from_analysis_result(
    result: Optional[Dict[str, Any]],
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[str]]:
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

def make_analysis_copy(src: Path, dst_dir: Path, base_stem: str, max_side: int = 480) -> Path:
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
    vals = shap_values[0].values
    feature_names = list(X_all.columns)
    x_vals_0 = X_all.iloc[0].values

    bad_indices = np.argsort(vals)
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
                continue
            if g is not None:
                seen_groups.add(g)

        bad_items.append({"name": fname, "value": xval, "shap": float(vals[idx])})
        if len(bad_items) == top_k:
            break

    return bad_items

def build_final_prompt(
    bad_items: list[Dict[str, float]],
    brand: str | None,
    shoes_top1: str | None = None,
    shoes_lab: Optional[Tuple[float, float, float]] = None,
) -> str:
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
    if brand and brand.lower() != "other" and shoes_lab is not None:
        try:
            color_suggestion = select_colors_for_brand(
                brand=brand,
                shoe_lab=shoes_lab,
                bad_items=bad_items,
                csv_path=str(_get_model_path("brand_colors_df.csv")),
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
                    + "のみを使用し，部屋で撮影したような自然な色合いとすること．\n"
                    + "- 色味は実際の部屋にあるような自然な色に調整すること．\n"
                )

            if s_rug:
                color_prompt += (" " + s_rug + "をごく控えめなアクセントとして用いること。")

    if not rule_prompt and not color_prompt:
        base_brand = brand if brand else "このブランド"
        rule_prompt = (
            f"{base_brand}のスニーカー商品ページ向けに、"
            "明るくクリーンな背景、十分な光量、靴全体がわかる自然な角度、"
            "不要な情報を排除した構図で魅力が伝わる写真に整えること。"
        )

    final_prompt = (initial_prompt + color_prompt + " " + rule_prompt).strip()
    return final_prompt

# ブランド選択 UI とアップロード UI を描画する
def render_brand_and_upload_section(brand_options: list[str]) -> tuple[str, str, Any]:
    """
    入力：brand_options(list[str]型)
    出力：選択ブランド、有効ブランド名、アップロードファイルのタプル(tuple[str, str, Any]型)
    入力，出力の具体例：ブランド選択とファイルアップローダーを表示し、`("nike", "nike", uploaded_file)` のような値を返す。
    """
    topL, topR = st.columns([1, 1.2])

    with topL:
        st.markdown("<div class='section-label'>ブランド</div>", unsafe_allow_html=True)
        selected_brand = st.selectbox(
            "ブランドを選択してください",
            options=brand_options,
            index=brand_options.index(st.session_state["brand_for_color_suggestion"])
            if st.session_state["brand_for_color_suggestion"] in brand_options else 0,
            key="brand_select_box",
            label_visibility="collapsed",
        )

        if selected_brand == "other":
            custom = st.text_input(
                "ブランド名を入力してください",
                value=st.session_state.get("custom_brand_name", ""),
                key="custom_brand_input",
                label_visibility="collapsed",
                placeholder="ブランド名（任意）",
            ).strip()
            if custom:
                st.session_state["custom_brand_name"] = custom
                effective_brand = custom
            else:
                effective_brand = ""
        else:
            effective_brand = selected_brand

        st.session_state["brand_for_color_suggestion"] = effective_brand or "nike"

    with topR:
        st.markdown("<div class='section-label'>商品画像アップロード</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "商品画像をアップロード",
            type=["jpg", "jpeg", "png", "heic"],
            accept_multiple_files=False,
            key="upload_main",
            label_visibility="collapsed",
        )
        st.markdown("<div class='subtle'>※ JPG / PNG / HEIC 対応</div>", unsafe_allow_html=True)

    return selected_brand, effective_brand, uploaded_file

# 新しいアップロード画像を保存し、関連状態を更新する
def handle_uploaded_file(uploaded_file: Any, selected_brand: str, effective_brand: str, save_dir: Path) -> None:
    """
    入力：uploaded_file(Any型), selected_brand(str型), effective_brand(str型), save_dir(Path型)
    出力：なし(None型)
    入力，出力の具体例：アップロード画像を保存し、`st.session_state["uploaded_image_path"]` などを更新する。
    """
    if uploaded_file is None:
        return

    buf = uploaded_file.getbuffer()
    current_file_id = f"{uploaded_file.name}_{hashlib.sha1(buf.tobytes()).hexdigest()}_{len(buf)}"
    if st.session_state.get("uploaded_file_id") == current_file_id:
        return

    st.session_state["upload_seq"] += 1
    seq = int(st.session_state["upload_seq"])
    st.session_state["current_upload_seq"] = seq

    suffix = Path(uploaded_file.name).suffix.lower()
    raw_brand = effective_brand if selected_brand == "other" else selected_brand
    if not raw_brand:
        raw_brand = "other"

    base_stem = build_upload_basestem(seq, raw_brand)
    st.session_state["current_upload_basestem"] = base_stem
    raw_path = save_dir / f"{base_stem}{suffix}"

    with open(raw_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        img = Image.open(raw_path)
        img = ImageOps.exif_transpose(img)
    except Exception as e:
        st.error(f"画像の読み込みに失敗しました: {e}")
        raw_path.unlink(missing_ok=True)
        return

    if suffix == ".heic":
        converted = save_dir / f"{base_stem}.jpg"
        try:
            img.convert("RGB").save(converted, format="JPEG", quality=92, subsampling=1)
            raw_path.unlink(missing_ok=True)
            st.session_state["uploaded_image_path"] = str(converted)
        except Exception as e:
            st.error(f"HEICの変換に失敗しました: {e}")
            return
    else:
        try:
            if suffix in (".jpg", ".jpeg"):
                img.convert("RGB").save(raw_path, format="JPEG", quality=92, subsampling=1)
            else:
                img.save(raw_path)
            st.session_state["uploaded_image_path"] = str(raw_path)
        except Exception as e:
            st.warning(f"保存処理で警告: {e}")

    st.session_state["uploaded_file_id"] = current_file_id
    st.session_state["analysis_done"] = False
    st.session_state["generation_done"] = False
    st.session_state["bad_items"] = []
    st.session_state["generated_image_path"] = None
    st.session_state["analysis_image_path"] = None
    st.session_state["shoes_L"] = None
    st.session_state["shoes_a"] = None
    st.session_state["shoes_b"] = None
    st.session_state["shoes_top1_name"] = None

# 入力画像と改善画像のメイン表示領域を描画する
def render_main_image_columns() -> bool:
    """
    入力：なし
    出力：解析ボタンが押されたかどうか(bool型)
    入力，出力の具体例：入力画像と改善画像の2カラムを表示し、解析ボタン押下時に `True` を返す。
    """
    st.markdown("<div id='main_two_col_anchor'></div>", unsafe_allow_html=True)
    mainL, mainR = st.columns([1, 1], gap="large")

    with mainL:
        st.markdown("## 入力画像")
        analyze_button = False
        if st.session_state.get("uploaded_image_path"):
            uploaded_path = Path(st.session_state["uploaded_image_path"])
            try:
                render_square_image_card_from_path(uploaded_path, caption="", size_px=DISPLAY_IMG_SIZE)
            except Exception as e:
                st.error(f"画像表示に失敗しました: {e}")
            analyze_button = centered_button("解析", key="btn_analyze", shift_right=0.2)
        else:
            st.info("上部から画像をアップロードしてください。")

    with mainR:
        st.markdown("## 改善後の画像")
        if st.session_state.get("generation_done") and st.session_state.get("generated_image_path"):
            gen_path = Path(st.session_state["generated_image_path"])
            try:
                render_square_image_card_from_path(gen_path, caption="", size_px=DISPLAY_IMG_SIZE)
            except Exception as e:
                st.error(f"画像表示に失敗しました: {e}")
        else:
            st.info("解析後、「改善画像例を生成」を押すと表示されます。")

    return analyze_button

# 売れにくい要素一覧と生成ボタンを描画する
def render_bad_items_section() -> bool:
    """
    入力：なし
    出力：生成ボタンが押されたかどうか(bool型)
    入力，出力の具体例：解析結果カード一覧を表示し、生成ボタン押下時に `True` を返す。
    """
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("## 売れにくい要素")

    if not st.session_state.get("analysis_done"):
        st.info("解析後に表示されます。")
        return False

    bad_items = st.session_state["bad_items"]
    shoes_top1_name = st.session_state.get("shoes_top1_name")
    center_col1, center_col2, center_col3 = st.columns([1, 3, 1])

    with center_col2:
        st.markdown("<div class='bad-items-scroll'>", unsafe_allow_html=True)
        for item in bad_items:
            feature = item["name"]
            value = item["value"]
            headline = translate_colors_in_text(_fixed_headline_for_feature(feature, value, shoes_top1_name))
            action = translate_colors_in_text(_fixed_action_for_feature(feature, value, shoes_top1_name))

            st.markdown(
                f"""
                <div class="bad-card">
                  <div class="bad-card-row">
                    <div class="bad-card-title">{headline}</div>
                    <div class="bad-card-action"><span class="label">改善：</span>{action}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    return centered_button("改善画像例を生成", key="btn_generate", shift_right=0.2)

# =========================================================
# ★ 表示画像サイズ（入力/改善後で完全統一 & 大きめ）
# =========================================================
DISPLAY_IMG_SIZE = 420  # ← 520〜640くらいで好み調整OK

# ================== 背景・タイトル ==================
def _get_background_image_path() -> str | None:
    """背景画像のパス取得（存在チェック付き）"""
    candidates = [
        PROJECT_ROOT / "data" / "assets" / "system7.jpg",
        PROJECT_ROOT / "system7.jpg",
        SCRIPT_DIR / "system7.jpg",
        Path.cwd() / "system7.jpg",
        Path("system7.jpg"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None

bg_image_path = _get_background_image_path()
_base64_img = get_base64_image(bg_image_path) if bg_image_path else None
st.markdown(
    f"""
    <style>
    :root {{
        --img-size: {DISPLAY_IMG_SIZE}px;
    }}

    /* ===== ベース ===== */
    .stApp {{
        {"background-image: url('data:image/jpeg;base64," + _base64_img + "');" if _base64_img else ""};
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        font-family: "Segoe UI", sans-serif;
    }}

    /* 画像を大きく見せるため max-width を拡大 */
    .block-container {{
        padding-top: 2.1rem !important;
        padding-bottom: 1.2rem !important;
        max-width: 1480px; /* ★拡大 */
    }}

    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}
    div[data-testid="stToolbar"] {{
        visibility: hidden;
        height: 0 !important;
    }}

    div[data-testid="stVerticalBlock"] {{
        gap: 0.55rem;
    }}

    html, body {{
        font-size: 18px;
    }}

    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li {{
        font-size: 17px !important;
        line-height: 1.55;
    }}

    .main-title {{
        font-size: 48px;
        font-weight: 900;
        line-height: 1.2;
        margin: 0.8rem auto 1.0rem;
        text-align: center;
        color: #111827;
        background-color: {"rgba(255, 255, 255, 0.94)" if _base64_img else "#ffffff"};
        border: 1px solid rgba(0,0,0,0.10);
        border-radius: 18px;
        padding: 1.0rem 1.2rem;
        max-width: 1100px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.06);
        overflow: visible;
    }}

    .section-label {{
        font-size: 20px;
        font-weight: 900;
        margin: 0.25rem 0 0.35rem;
        color: #111827;
    }}

    .subtle {{
        font-size: 15px;
        color: #374151;
        opacity: 0.95;
        margin: 0.2rem 0 0.0rem;
    }}

    label, .stSelectbox, .stTextInput, .stFileUploader {{
        font-size: 16px !important;
    }}
    div[data-baseweb="select"] span {{
        font-size: 16px !important;
    }}
    input[type="text"] {{
        font-size: 16px !important;
    }}

    div[data-testid="stMarkdownContainer"] h2 {{
        text-align: center;
        font-weight: 900;
        margin-top: 0.15rem;
        margin-bottom: 0.55rem;
        letter-spacing: 0.02em;
    }}

    .stButton > button {{
        padding: 0.62rem 1.85rem;
        font-size: 16px;
        font-weight: 900;
        border-radius: 999px;
        border: 1px solid rgba(0,0,0,0.15);
        box-shadow: 0 2px 6px rgba(0,0,0,0.07);
    }}

    /* ★ボタン中央寄せ（保険で強めに） */
    div.stButton {{
        display: flex !important;
        justify-content: center !important;
    }}
    div.stButton > button {{
        margin: 0.18rem 0 0.25rem;
    }}
    /* Streamlitの環境差分対策（効く環境だけ効けばOK） */
    div[data-testid="column"] div.stButton {{
        display: flex !important;
        justify-content: center !important;
    }}

    div[data-testid="stFileUploadDropzone"] {{
        background-color: rgba(255,255,255,0.88) !important;
        border: 1px dashed rgba(0,0,0,0.28) !important;
        border-radius: 16px !important;
        padding: 0.95rem 0.95rem !important;
        box-shadow: 0 2px 10px rgba(0,0,0,0.04);
    }}

    .divider {{
        height: 1px;
        background: rgba(0,0,0,0.14);
        margin: 0.8rem 0 0.8rem;
        border-radius: 99px;
    }}

    /* ★ 画像カード（HTML描画） */
    .img-card {{
        width: min(var(--img-size), 100%);
        margin: 0.2rem auto 0.35rem;
        background: rgba(255,255,255,0.92);
        border: 1px solid rgba(0,0,0,0.10);
        border-radius: 18px;
        padding: 12px;
        box-shadow: 0 8px 22px rgba(0,0,0,0.07);
    }}
    .img-card img {{
        width: 100%;
        height: auto;
        border-radius: 14px;
        display: block;
    }}
    .img-cap {{
        text-align: center;
        font-weight: 800;
        font-size: 15px;
        color: #111827;
        margin-top: 8px;
        opacity: 0.95;
    }}

    /* info枠 */
    div[data-testid="stAlert"] {{
        font-size: 16px !important;
    }}

    /* 右カラムをsticky */
    #main_two_col_anchor + div[data-testid="stHorizontalBlock"] > div:nth-child(2) {{
        position: sticky;
        top: 1.1rem;
        align-self: flex-start;
    }}

    .bad-items-scroll {{
        max-height: 380px;
        overflow-y: auto;
        padding-right: 6px;
        margin-top: 0.25rem;
    }}
    .bad-items-scroll::-webkit-scrollbar {{
        width: 8px;
    }}
    .bad-items-scroll::-webkit-scrollbar-thumb {{
        background: rgba(17,24,39,0.18);
        border-radius: 10px;
    }}

    .bad-card {{
        background: #FFFFFF;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 20px 24px;
        box-shadow: 0 4px 12px rgba(17,24,39,.08);
        margin: 0 auto 16px;
        max-width: 980px;
        width: 100%;
    }}
    .bad-card-title {{
        font-size: 22px;
        font-weight: 900;
        line-height: 1.3;
        color: #111827;
        flex: 1 1 260px;
    }}
    .bad-card-action {{
        font-size: 18px;
        color: #374151;
        line-height: 1.45;
        flex: 2 1 380px;
        text-align: left;
        word-break: break-word;
    }}
    .bad-card-action .label {{
        font-size: 18px;
        font-weight: 900;
        color: #111827;
        margin-right: 8px;
        white-space: nowrap;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='main-title'>商品撮影支援システム</div>", unsafe_allow_html=True)

# HEIC対応
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

# =========================================================
# 保存関連の状態を初期化
# =========================================================
ensure_storage_ready()
STORAGE_DIRS = st.session_state["storage_dirs"]
init_app_state()

BRAND_OPTIONS = [
    "nike", "adidas", "asics", "onitsuka_tiger", "converse",
    "salomon", "new_balance", "vans", "puma", "reebok", "other",
]

# 入力画像の保存先ディレクトリ
SAVE_DIR = STORAGE_DIRS["input"]
SAVE_DIR.mkdir(exist_ok=True)

# =========================================================
# 上段2カラム：左=ブランド / 右=アップロード
# =========================================================
topL, topR = st.columns([1, 1.2])

with topL:
    st.markdown("<div class='section-label'>ブランド</div>", unsafe_allow_html=True)
    selected_brand = st.selectbox(
        "ブランドを選択してください",
        options=BRAND_OPTIONS,
        index=BRAND_OPTIONS.index(st.session_state["brand_for_color_suggestion"])
        if st.session_state["brand_for_color_suggestion"] in BRAND_OPTIONS else 0,
        key="brand_select_box",
        label_visibility="collapsed",
    )

    if selected_brand == "other":
        custom = st.text_input(
            "ブランド名を入力してください",
            value=st.session_state.get("custom_brand_name", ""),
            key="custom_brand_input",
            label_visibility="collapsed",
            placeholder="ブランド名（任意）",
        ).strip()
        if custom:
            st.session_state["custom_brand_name"] = custom
            effective_brand = custom
        else:
            effective_brand = ""
    else:
        effective_brand = selected_brand

    st.session_state["brand_for_color_suggestion"] = effective_brand or "nike"

with topR:
    st.markdown("<div class='section-label'>商品画像アップロード</div>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "商品画像をアップロード",
        type=["jpg", "jpeg", "png", "heic"],
        accept_multiple_files=False,
        key="upload_main",
        label_visibility="collapsed"
    )
    st.markdown("<div class='subtle'>※ JPG / PNG / HEIC 対応</div>", unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

# =========================================================
# アップロード処理
# =========================================================
if uploaded_file is not None:
    buf = uploaded_file.getbuffer()
    current_file_id = f"{uploaded_file.name}_{hashlib.sha1(buf.tobytes()).hexdigest()}_{len(buf)}"

    if st.session_state.get("uploaded_file_id") != current_file_id:
        st.session_state["upload_seq"] += 1
        seq = int(st.session_state["upload_seq"])
        st.session_state["current_upload_seq"] = seq

        suffix = Path(uploaded_file.name).suffix.lower()

        raw_brand = effective_brand if selected_brand == "other" else selected_brand
        if not raw_brand:
            raw_brand = "other"
        base_stem = build_upload_basestem(seq, raw_brand)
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
            st.session_state["analysis_image_path"] = None
            st.session_state["shoes_L"] = None
            st.session_state["shoes_a"] = None
            st.session_state["shoes_b"] = None
            st.session_state["shoes_top1_name"] = None

# =========================================================
# ★ メイン領域（2カラム同幅で見栄え統一）
#   左：入力画像 → 解析
#   右：改善後画像（sticky）
# =========================================================
st.markdown("<div id='main_two_col_anchor'></div>", unsafe_allow_html=True)

mainL, mainR = st.columns([1, 1], gap="large")

# --- 左カラム ---
with mainL:
    st.markdown("## 入力画像")

    analyze_button = False
    if st.session_state.get("uploaded_image_path"):
        uploaded_path = Path(st.session_state["uploaded_image_path"])
        try:
            render_square_image_card_from_path(uploaded_path, caption="", size_px=DISPLAY_IMG_SIZE)
        except Exception as e:
            st.error(f"画像表示に失敗しました: {e}")

        # ★必ず中央に配置
        analyze_button = centered_button("解析", key="btn_analyze", shift_right=0.2)
    else:
        st.info("上部から画像をアップロードしてください。")

# --- 右カラム（sticky） ---
with mainR:
    st.markdown("## 改善後の画像")

    if st.session_state.get("generation_done") and st.session_state.get("generated_image_path"):
        gen_path = Path(st.session_state["generated_image_path"])
        try:
            render_square_image_card_from_path(gen_path, caption="", size_px=DISPLAY_IMG_SIZE)
        except Exception as e:
            st.error(f"画像表示に失敗しました: {e}")
    else:
        st.info("解析後、「改善画像例を生成」を押すと表示されます。")

# ---------------------------------------------------------
# ここから「売れにくい要素」をページ中央に配置
# ---------------------------------------------------------
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown("## 売れにくい要素")

if st.session_state.get("analysis_done"):
    bad_items = st.session_state["bad_items"]
    shoes_top1_name = st.session_state.get("shoes_top1_name")

    center_col1, center_col2, center_col3 = st.columns([1, 3, 1])
    with center_col2:
        st.markdown("<div class='bad-items-scroll'>", unsafe_allow_html=True)

        for item in bad_items:
            feature = item["name"]
            value = item["value"]
            headline = translate_colors_in_text(_fixed_headline_for_feature(feature, value, shoes_top1_name))
            action = translate_colors_in_text(_fixed_action_for_feature(feature, value, shoes_top1_name))

            st.markdown(
                f"""
                <div class="bad-card">
                  <div class="bad-card-row">
                    <div class="bad-card-title">{headline}</div>
                    <div class="bad-card-action"><span class="label">改善：</span>{action}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # ★必ず中央に配置
    generate_button = centered_button("改善画像例を生成", key="btn_generate", shift_right=0.2)
else:
    st.info("解析後に表示されます。")
    generate_button = False

# =========================================================
# 解析処理（ボタン押下）
# =========================================================
if analyze_button:
    import time
    t0 = time.perf_counter()
    with st.spinner("解析中..."):
        try:
            (
                angle_model,
                angle_labels,
                box_model,
                box_labels,
                models_bundle,
                xgb_model,
            ) = _load_resources()

            uploaded_path = Path(st.session_state["uploaded_image_path"])

            base_stem = get_current_upload_basestem()

            analysis_path = make_analysis_copy(
                src=uploaded_path,
                dst_dir=STORAGE_DIRS["analysis"],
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

            shoes_L, shoes_a, shoes_b, shoes_top1_name = extract_shoes_lab_from_analysis_result(shoes_analysis)
            st.session_state["shoes_L"] = shoes_L
            st.session_state["shoes_a"] = shoes_a
            st.session_state["shoes_b"] = shoes_b
            st.session_state["shoes_top1_name"] = shoes_top1_name

            df_all = pd.concat([df_angle, df_box, df_colorlayout], axis=1)
            X_all = build_X_for_xgb(df_all, xgb_model)

            bg_path = _get_model_path("system_mercari_2050_data.csv")
            if bg_path.exists():
                try:
                    df_bg = pd.read_csv(str(bg_path))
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
                analysis_done=True,
                generation_done=False,
                generated_image_path=None,
            )

            st.rerun()

        except Exception as e:
            st.error(f"解析に失敗しました: {e}")
            import traceback
            st.error(traceback.format_exc())

# =========================================================
# 生成処理（ボタン押下）
# =========================================================
if generate_button:
    api_key = OPENAI_API_KEY
    if not api_key:
        st.error("OPENAI_API_KEY が環境変数に設定されていません。")
    else:
        with st.spinner("生成中..."):
            try:
                analysis_path = st.session_state.get("analysis_image_path")
                img_path = Path(analysis_path)
                brand = st.session_state.get("brand_for_color_suggestion", "")

                bad_items = st.session_state.get("bad_items", [])

                shoes_L = st.session_state.get("shoes_L")
                shoes_a = st.session_state.get("shoes_a")
                shoes_b = st.session_state.get("shoes_b")
                shoes_top1_name = st.session_state.get("shoes_top1_name")

                shoes_lab = None
                if (shoes_L is not None) and (shoes_a is not None) and (shoes_b is not None):
                    shoes_lab = (float(shoes_L), float(shoes_a), float(shoes_b))

                final_prompt = build_final_prompt(
                    bad_items=bad_items,
                    brand=brand,
                    shoes_top1=shoes_top1_name,
                    shoes_lab=shoes_lab,
                )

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

                st.session_state["gen_seq"] += 1
                gseq = int(st.session_state["gen_seq"])
                base_stem = get_current_upload_basestem()

                gen_name = f"{base_stem}_gen-{gseq}.png"
                gen_path = STORAGE_DIRS["generated"] / gen_name
                gen_img.convert("RGB").save(gen_path, format="PNG", optimize=True)

                st.session_state.update(
                    generated_image_path=str(gen_path),
                    final_prompt=final_prompt,
                    generation_done=True,
                )

                st.rerun()

            except Exception as e:
                st.error(f"画像生成に失敗しました: {e}")
                import traceback
                st.error(traceback.format_exc())
