# color_layout_features.py
from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import pandas as pd

# あなたの既存モジュール
import shoes_background_color_extraction as color_mod
from skimage.color import deltaE_ciede2000  # pip install scikit-image

# === 基本色（Level-1） ======================================================
LEVEL1_COLORS: List[str] = [
    "Red", "Blue", "Green", "Yellow", "Yellow green",
    "Purple", "Pink", "Olive", "Orange", "Brown",
    "White", "Black", "Gray",
]
ACHROMATIC = {"Gray", "White", "Black"}  # 無彩色

# === PCCS 24色（Labの代表点） ==============================================
_PCCS24_LAB = {
  1:[41,56,8], 2:[48,57,23], 3:[44,49,32], 4:[57,50,50],
  5:[62,36,64], 6:[71,21,71], 7:[75,9,82], 8:[79,0,83],
  9:[75,-9,79],10:[72,-26,75],11:[63,-47,52],12:[57,-52,22],
  13:[52,-52,6],14:[47,-47,-9],15:[43,-36,-21],16:[41,-25,-32],
  17:[38,-12,-40],18:[37,-2,-45],19:[36,10,-42],20:[37,20,-39],
  21:[40,31,-36],22:[37,36,-29],23:[35,42,-22],24:[39,51,-7]
}

# Level-1 の「有彩10色」代表Lab（あなたの元コードの値を使用）
_BASIC_L1_LAB = {
    "Pink": [67, 39, 7],
    "Red": [42, 58, 22],
    "Orange": [62, 31, 54],
    "Brown": [37, 20, 28],
    "Yellow": [75, 2, 54],
    "Olive": [43, -4, 34],
    "Yellow green": [74, -29, 57],
    "Green": [70, -41, 9],
    "Blue": [49, 7, -45],
    "Purple": [49, 58, -46],
}

# === ユーティリティ ==========================================================
def _as_str_path(p: str | Path) -> str:
    return str(p if isinstance(p, (str, bytes)) else Path(p))

def _de2000(a, b) -> float:
    A = np.array(a, dtype=float).reshape(1, 1, 3)
    B = np.array(b, dtype=float).reshape(1, 1, 3)
    return float(deltaE_ciede2000(A, B))

def _circular_gap(i: int, j: int, N: int = 24) -> int:
    d = abs(i - j) % N
    return min(d, N - d)

def _closest_pccs_index_for_basic_colors() -> pd.DataFrame:
    """Level-1有彩10色 → 最も近いPCCS24インデックスを割り当て"""
    rows = []
    for name, lab in _BASIC_L1_LAB.items():
        best_idx, best_dist = None, float("inf")
        for idx, p_lab in _PCCS24_LAB.items():
            d = _de2000(lab, p_lab)
            if d < best_dist:
                best_idx, best_dist = int(idx), d
        rows.append({"basic_color": name, "nearest_pccs_idx": best_idx})
    return pd.DataFrame(rows)

def _build_relations(mapping_df: pd.DataFrame) -> tuple[dict, dict]:
    """PCCSインデックスに基づく 類似/補色 の対応表を構築"""
    name_to_idx = dict(zip(mapping_df["basic_color"], mapping_df["nearest_pccs_idx"]))
    names = list(name_to_idx.keys())

    def _complement_fallback(idx_n: int) -> Optional[str]:
        # 補色(11,12)が1つも見つからない場合、最も近いギャップを採用
        best = None  # (dist_to_11_12, gap, other)
        for other in names:
            idx_m = int(name_to_idx[other])
            gap = _circular_gap(idx_n, idx_m, 24)
            dist_to_comp = min(abs(gap - 11), abs(gap - 12))
            cand = (dist_to_comp, gap, other)
            if (best is None) or (cand < best):
                best = cand
        return best[2] if best else None

    similar_map: dict[str, set[str]] = {}
    complement_map: dict[str, set[str]] = {}
    for name in names:
        idx_n = int(name_to_idx[name])
        sim_set, comp_set = set(), set()
        for other in names:
            if other == name:
                continue
            idx_m = int(name_to_idx[other])
            gap = _circular_gap(idx_n, idx_m, 24)
            if (idx_m == idx_n) or (1 <= gap <= 3):
                sim_set.add(other)
            if 11 <= gap <= 12:
                comp_set.add(other)
        if not comp_set:
            fb = _complement_fallback(idx_n)
            if fb:
                comp_set.add(fb)
        similar_map[name] = sim_set
        complement_map[name] = comp_set
    return similar_map, complement_map

# === 色温度（PCCS 24区分） ==================================================
_WARM_24    = {1, 2, 3, 4, 5, 6, 7, 8}
_NEUTRAL_24 = {9, 10, 11, 12, 21, 22, 23, 24}
_COOL_24    = {13, 14, 15, 16, 17, 18, 19, 20}
_FORCE_COOL = {"White", "Black", "Gray"}  # 無彩は寒色扱い

def _idx24_to_temp(idx24: int) -> Optional[str]:
    if idx24 in _WARM_24: return "暖色"
    if idx24 in _COOL_24: return "寒色"
    if idx24 in _NEUTRAL_24: return "中性色"
    return None

# === メイン：画像パス → 1行DataFrame ======================================
def build_color_layout_df(
    image_path: str | Path,
    models_bundle: Dict[str, Any],
    *,
    conf_thresh: float = 0.20,
    iou_thresh: float = 0.60,
    k_for_level1: int = 5,
    k_for_lab_peaks: int = 3,
    quantize_step: Optional[int] = None,
) -> pd.DataFrame:
    """
    入力:
      - image_path: 画像ファイルのパス
      - models_bundle: YOLO/SAMなど color_mod.analyse_one_image が使うバンドル
    出力:
      - 残りの説明変数（色彩・構図・類似/補色・色温度ワンホット）をまとめた 1行DataFrame
    例外:
      - 解析に失敗した場合でも、既知列をゼロ埋めした1行DataFrameを返す（堅牢化）
    """
    p = _as_str_path(image_path)

    # 1) 画像解析（色・配置の連続値 + カテゴリ）
    try:
        element = color_mod.analyse_one_image(
            img_path=p,
            models=models_bundle,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            k_for_level1=k_for_level1,
            k_for_lab_peaks=k_for_lab_peaks,
            quantize_step=quantize_step,
        )
    except Exception:
        element = {}

    # 2) 連続値＋基本カテゴリ（1位色や占有率など）
    bg_L = element.get("bg_L_mean")
    sh_L = element.get("sh_L_mean")
    bg_C = element.get("bg_C_mean")
    sh_C = element.get("sh_C_mean")

    base_row = {
        "背景画像色1位":            element.get("background_top1"),
        "靴の色1位":               element.get("shoes_top1"),
        "背景色1位の占有率":        element.get("background_top1_share", 0.0),
        "背景色2位の占有率":        element.get("background_top2_share", 0.0),
        "背景色3位の占有率":        element.get("background_top3_share", 0.0),
        "靴の占有率":              element.get("shoes_ratio", 0.0),
        "背景平均明度(L値)":       (0.0 if bg_L is None else bg_L),
        "背景の彩度半径C":         (0.0 if bg_C is None else bg_C),
        "明度コントラスト(背景-靴)": 0.0 if (bg_L is None or sh_L is None) else (bg_L - sh_L),
        "彩度コントラスト(背景-靴)": 0.0 if (bg_C is None or sh_C is None) else (bg_C - sh_C),
        "水平方向の位置":          element.get("x_center_norm", 0.0),
        "垂直方向の位置":          element.get("y_center_norm", 0.0),
        "中心からの距離":          element.get("d_from_center_norm", 0.0),
    }
    df_base = pd.DataFrame([base_row])

    # 3) 背景色/靴色のワンホット（1位のみ＋背景2位3位）
    def _one_hot(prefix: str, value: Optional[str]) -> dict:
        return {f"{prefix}_{c}": int(value == c) for c in LEVEL1_COLORS}

    row_dummy = {}
    row_dummy.update(_one_hot("背景画像色1位", element.get("background_top1")))
    row_dummy.update(_one_hot("背景画像色2位", element.get("background_top2")))
    row_dummy.update(_one_hot("背景画像色3位", element.get("background_top3")))
    row_dummy.update(_one_hot("靴の色1位",    element.get("shoes_top1")))
    df_dummy = pd.DataFrame([row_dummy])

    # 4) 有彩/無彩の組み合わせフラグ
    bg1 = df_base.loc[0, "背景画像色1位"]
    sh1 = df_base.loc[0, "靴の色1位"]
    bg_is_ach = (bg1 in ACHROMATIC)
    sh_is_ach = (sh1 in ACHROMATIC)
    comb_row = {
        "背景有彩_靴有彩": int((not bg_is_ach) and (not sh_is_ach)),
        "背景有彩_靴無彩": int((not bg_is_ach) and sh_is_ach),
        "背景無彩_靴有彩": int(bg_is_ach and (not sh_is_ach)),
        "背景無彩_靴無彩": int(bg_is_ach and sh_is_ach),
    }
    df_comb = pd.DataFrame([comb_row])

    # 5) 類似色/補色フラグ（PCCS近似に基づく）
    mapping_df = _closest_pccs_index_for_basic_colors()
    name_to_idx = dict(zip(mapping_df["basic_color"], mapping_df["nearest_pccs_idx"]))
    similar_map, complement_map = _build_relations(mapping_df)

    def _is_similar(c1, c2) -> int:
        if (c1 in ACHROMATIC) or (c2 in ACHROMATIC) or (pd.isna(c1) or pd.isna(c2)):
            return 0
        return int((c2 in similar_map.get(c1, set())) or (c1 in similar_map.get(c2, set())))

    def _is_complement(c1, c2) -> int:
        if (c1 in ACHROMATIC) or (c2 in ACHROMATIC) or (pd.isna(c1) or pd.isna(c2)):
            return 0
        return int((c2 in complement_map.get(c1, set())) or (c1 in complement_map.get(c2, set())))

    pair_row = {
        "類似色フラグ": _is_similar(sh1, bg1),
        "補色フラグ":   _is_complement(sh1, bg1),
    }
    df_pair = pd.DataFrame([pair_row])

    # 6) 色温度（背景のみワンホット）
    def _basic_to_temp(name: Optional[str]) -> Optional[str]:
        if (name is None) or (isinstance(name, float) and pd.isna(name)):
            return None
        key = str(name)
        if key in _FORCE_COOL:
            return "寒色"
        idx24 = name_to_idx.get(key)
        return _idx24_to_temp(int(idx24)) if idx24 is not None else None

    bg_temp = _basic_to_temp(bg1)
    df_temp = pd.DataFrame([{
        "背景色温度": bg_temp,
        "背景色温度_暖": int(bg_temp == "暖色"),
        "背景色温度_中": int(bg_temp == "中性色"),
        "背景色温度_寒": int(bg_temp == "寒色"),
    }])

    # 7) 結合して返す
    df_final = pd.concat([df_base, df_dummy, df_comb, df_pair, df_temp], axis=1)

    # 数値カラムのNaNを0寄せ（安全運用）
    num_cols = df_final.select_dtypes(include=[np.number]).columns
    df_final[num_cols] = df_final[num_cols].fillna(0)

    return df_final
# === Lab K=3 パレット抽出 & 表示補助 =========================================
from skimage.color import lab2rgb

def _lab_to_hex(lab_triplet: list[float] | tuple[float, float, float]) -> str:
    """
    Lab(※L∈[0,100], a,bだいたい[-128,127]想定) → #RRGGBB
    """
    arr = np.array(lab_triplet, dtype=float).reshape(1, 1, 3)
    rgb = lab2rgb(arr)  # 0..1
    r, g, b = (rgb[0, 0, :] * 255.0).clip(0, 255).astype(np.uint8)
    return f"#{r:02X}{g:02X}{b:02X}"

def _pick_lab_k3_from_element(element):
    if 'kmeans3_centers_lab' in element:
        v = element['kmeans3_centers_lab']
    else:
        return []

    out = []
    for t in v[:3]:  # 先頭3つだけ
        L, a, b = t[0], t[1], t[2]
        out.append([float(L), float(a), float(b)])
    return out


def get_lab_palette_df(
    image_path: str | Path,
    models_bundle: Dict[str, Any],
    *,
    conf_thresh: float = 0.20,
    iou_thresh: float = 0.60,
    k_for_level1: int = 5,
    k_for_lab_peaks: int = 3,
    quantize_step: Optional[int] = None,
) -> pd.DataFrame:
    """
    入力画像を analyse_one_image で解析し、K=3 の代表Labを取り出して
    rank, L, a, b, hex の1行=1色 の DataFrame を返す。
    代表Labが見つからない場合は空DataFrame。
    """
    p = _as_str_path(image_path)
    try:
        element = color_mod.analyse_one_image(
            img_path=p,
            models=models_bundle,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            k_for_level1=k_for_level1,
            k_for_lab_peaks=k_for_lab_peaks,
            quantize_step=quantize_step,
        )
    except Exception:
        element = {}

    labs = _pick_lab_k3_from_element(element)
    rows = []
    for i, lab in enumerate(labs, start=1):
        L, a, b = lab
        rows.append({
            "rank": i,
            "L": float(L),
            "a": float(a),
            "b": float(b),
            "hex": _lab_to_hex([L, a, b]),
        })
    return pd.DataFrame(rows, columns=["rank", "L", "a", "b", "hex"])

def render_palette_boxes(palette_df: pd.DataFrame, box_size_px: int = 56) -> None:
    """
    Streamlit上でパレットを横並びの色箱で表示（hex 列が必要）。
    """
    if palette_df is None or palette_df.empty or "hex" not in palette_df.columns:
        return
    boxes = []
    for _, r in palette_df.iterrows():
        color = str(r["hex"])
        title = f"#{r['rank']}  {color}"
        boxes.append(
            f"""
            <div style="
                display:inline-flex;align-items:center;gap:10px;
                margin-right:10px;margin-bottom:8px;">
              <div title="{title}"
                   style="width:{box_size_px}px;height:{box_size_px}px;
                          background:{color};border-radius:8px;border:1px solid rgba(0,0,0,.1);">
              </div>
              <div style="font-size:12px;color:#333;background:rgba(255,255,255,.8);
                          padding:4px 6px;border-radius:6px;border:1px solid rgba(0,0,0,.05);">
                rank={int(r['rank'])}<br/>
                L={r['L']:.1f}, a={r['a']:.1f}, b={r['b']:.1f}
              </div>
            </div>
            """
        )
    import streamlit as st
    st.markdown("".join(boxes), unsafe_allow_html=True)
def build_X_for_xgb(df_src: pd.DataFrame, xgb_model) -> pd.DataFrame:
    """
    学習済みxgb_modelが記憶しているfeature_namesに
    - 欠け列を0で追加
    - 余計な列をドロップ
    - 列順を揃える
    を行って推論用Xを返す
    """
    df = df_src.copy()
    # 列名の余分な空白を除去（全角半角の混在は手動で統一している前提）
    df.columns = [str(c).strip() for c in df.columns]

    booster = xgb_model.get_booster()
    model_cols = booster.feature_names  # 学習時の正解列順

    # 1) 欠け列を0で追加
    missing = [c for c in model_cols if c not in df.columns]
    for c in missing:
        df[c] = 0

    # 2) 余計な列は警告しつつ捨てる（文字列の説明列など）
    extra = [c for c in df.columns if c not in model_cols]
    if extra:
        print("[info] dropping extra cols not used by model:", extra)
        df = df.drop(columns=extra)

    # 3) 順序をモデルに合わせる
    X = df[model_cols].copy()

    # 4) すべて数値化（ダミー含めfloatでOK）
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    return X

