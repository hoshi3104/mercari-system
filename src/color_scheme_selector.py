from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np
from color_definitions import basic_colors_lab_lvl1
from calculate_ciede2000 import delta_e_ciede2000
from skimage.color import lab2rgb

@dataclass
class PaletteColor:
    name: str
    L: float
    a: float
    b: float

@dataclass
class BrandPalette:
    brand: str
    impression: str
    colors: List[PaletteColor]
    fstars_sum: float
    order: int
    csv_row: int

# brand(小文字) -> BrandPalette のリスト（1ブランド複数パレット想定）
BRAND_COLOR_SCHEMES: Dict[str, List[BrandPalette]] = {}

# 13色 + Unknown の代表Lab値（欠損時のフォールバック用）
BASIC_COLOR_LAB = basic_colors_lab_lvl1

# 「この特徴が bad_items に出ていたら3色配色ロジックを発火させる」対象
TARGET_PREFIXES = (
    "背景画像色1位_",
    "背景画像色2位_",
    "背景画像色3位_",
)
TARGET_OCC_FEATURES = (
    "背景色1位の占有率",
    "背景色2位の占有率",
    "背景色3位の占有率",
)

# =========================================================
# ★追加：color_prompt を抑制する判定（「逆バージョン」）
# =========================================================
SUPPRESS_COLOR_PROMPT_PREFIXES = ()

def _norm_color_name(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    t = str(s).strip()
    if not t:
        return None
    return t.lower()

def _should_suppress_color_prompt(bad_items: List[Dict[str, Any]]) -> bool:
    """
    bad_items に「背景画像色{1,2,3}位_◯◯（Blue等）」系が含まれていたら True。
    True の場合は color_prompt（=配色提案）を呼ばない。
    """
    if not bad_items:
        return False

    for item in bad_items:
        name = str(item.get("name", "")).strip()
        if not name:
            continue

        # "背景画像色1位_Blue..." / "背景画像色1位Blue..." の両方を抑える
        if any(name.startswith(p) for p in SUPPRESS_COLOR_PROMPT_PREFIXES):
            return True

    return False

def _safe_float(v: Any, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _find_color_idx_by_name(pal: BrandPalette, name: Optional[str]) -> Optional[int]:
    target = _norm_color_name(name)
    if not target or target == "unknown":
        return None
    for i, c in enumerate(pal.colors):
        if _norm_color_name(c.name) == target:
            return i
    return None


def _get_color_name(row: pd.Series, idx: int) -> Optional[str]:
    candidates = [
        f"Color{idx}_lvl1_name",
    ]
    for col in candidates:
        if col in row.index:
            val = row[col]
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _get_color_lab(row: pd.Series, idx: int, name: str) -> Tuple[float, float, float]:
    """
    L, a, b はあればCSVから、なければ BASIC_COLOR_LAB から。
    """
    fallback = BASIC_COLOR_LAB.get("Unknown", (50.0, 0.0, 0.0))
    base_L, base_a, base_b = BASIC_COLOR_LAB.get(name, fallback)
    L_col = f"Color{idx}_L"
    a_col = f"Color{idx}_a"
    b_col = f"Color{idx}_b"

    L = _safe_float(row.get(L_col, base_L), base_L)
    a = _safe_float(row.get(a_col, base_a), base_a)
    b = _safe_float(row.get(b_col, base_b), base_b)
    return (L, a, b)

def load_brand_color_schemes(csv_path: str | Path = "brand_colors_df.csv") -> None:
    """brand_colors_df.csv を読み込み、BRAND_COLOR_SCHEMES を初期化"""
    global BRAND_COLOR_SCHEMES
    if BRAND_COLOR_SCHEMES:
        return  # 既に読み込み済み

    path = Path(csv_path)
    if not path.exists():
        here = Path(__file__).resolve().parent
        candidates = [
            here.parent / "data" / "csv" / path.name,
            here / "data" / "csv" / path.name,
            here.parent / path.name,
        ]
        for candidate in candidates:
            if candidate.exists():
                path = candidate
                break
    if not path.exists():
        raise FileNotFoundError(f"brand color csv not found: {path}")

    df = pd.read_csv(path)

    for order, (csv_idx, row) in enumerate(df.iterrows()):
        if "brand" not in row.index:
            continue

        brand_raw = str(row["brand"]).strip()
        if not brand_raw:
            continue
        brand = brand_raw.lower()
        impression = str(row.get("impression", "")).strip()
        fstars = _safe_float(row.get("FStars_sum", 0.0), 0.0)

        colors: List[PaletteColor] = []
        for idx in (1, 2, 3):
            name = _get_color_name(row, idx)
            if not name:
                continue
            L, a, b = _get_color_lab(row, idx, name)
            colors.append(PaletteColor(name=name, L=L, a=a, b=b))

        # 3色揃っている前提だが、2色以上あれば一応パレットとして採用
        if len(colors) >= 2:
            pal = BrandPalette(
                brand=brand,
                impression=impression,
                colors=colors,
                fstars_sum=fstars,
                order=order,
                csv_row=int(csv_idx)
            )
            BRAND_COLOR_SCHEMES.setdefault(brand, []).append(pal)

# =========================================================
# 発火判定 & ヘルパ
# =========================================================

def _should_trigger_color_scheme(bad_items: List[Dict[str, Any]]) -> bool:
    """bad_items の中に対象特徴が1つでもあれば True"""
    if not bad_items:
        return False
    for item in bad_items:
        name = str(item.get("name", ""))
        if any(name.startswith(p) for p in TARGET_PREFIXES):
            return True
        if name in TARGET_OCC_FEATURES:
            return True
    return False


def _assign_floor_wall_from_two(
    c1: PaletteColor,
    c2: PaletteColor,
) -> Tuple[PaletteColor, PaletteColor]:
    """L値が低い方を床、高い方を壁"""
    return (c1, c2) if c1.L <= c2.L else (c2, c1)

def _select_palette_by_ciede2000(
    palettes: List[BrandPalette],
    shoe_lab: Tuple[float, float, float],
    shoe_color_name: Optional[str] = None,
    top_k: int = 3,
):
    """
    指定ロジック：
    - shoe_color_name が有効なら：
      1) shoe_color_name を含むパレットに絞る
      2) 各パレットで shoe_color_name と同名の色「だけ」を取り出す（比較対象は1色）
      3) FStars_sum 上位 top_k に絞る（同点は order が小さい方が上位）
      4) その色と shoe_lab の ΔE を計算し、ΔE最小のパレットを選ぶ
         タイブレーク: (-FStars_sum, order)

    - shoe_color_name が無効/候補0なら：従来フォールバック
      パレット内の全色を対象に (ΔE, -FStars_sum, order) 最小を選ぶ
    """
    target = _norm_color_name(shoe_color_name)
    top_k = int(top_k) if top_k is not None else 3
    if top_k <= 0:
        top_k = 3

    # -------------------------------------------------
    # shoe_color_name 指定がある場合：一致色のみで比較
    # -------------------------------------------------
    if target and target != "unknown":
        # (palette, idx_of_shoe_named_color) の候補を作る
        candidates: List[Tuple[BrandPalette, int]] = []
        for pal in palettes:
            idx = _find_color_idx_by_name(pal, shoe_color_name)
            if idx is not None:
                candidates.append((pal, idx))

        if candidates:
            # FStars_sum 上位 top_k に絞る（同点は order 小さい方を優先）
            candidates_sorted = sorted(
                candidates,
                key=lambda t: (-t[0].fstars_sum, t[0].order)
            )
            top = candidates_sorted[:min(top_k, len(candidates_sorted))]

            print(
                f"[INFO] filter by shoe_color_name='{shoe_color_name}': "
                f"{len(candidates)}/{len(palettes)} palettes -> top_k={len(top)} by FStars_sum"
            )
            print("[INFO] top candidate csv_row =", [p.csv_row for p, _ in top])

            # top_k の中で ΔE 最小（タイブレーク: -FStars, order）
            best_palette = None
            best_color_idx = None
            best_score = None  # (dE, -FStars, order)

            for pal, idx in top:
                col = pal.colors[idx]  # ★同名色だけを見る
                dE = delta_e_ciede2000(shoe_lab, (col.L, col.a, col.b))
                score = (dE, -pal.fstars_sum, pal.order)
                if best_score is None or score < best_score:
                    best_score = score
                    best_palette = pal
                    best_color_idx = idx

            return best_palette, best_color_idx

        else:
            print(f"[INFO] no palette contains shoe_color_name='{shoe_color_name}'. fallback to all-colors search.")

# =========================================================
# ★ skimage.color による Lab -> RGB/HEX 変換
# =========================================================

def lab_to_rgb01_skimage(L: float, a: float, b: float) -> Tuple[float, float, float]:
    """
    Lab(L*:0..100, a*,b*:通常スケール) -> sRGB(0..1)
    lab2rgb はガマット外で 0..1 を少し外れることがあるので clip する。
    """
    lab = np.array([[[L, a, b]]], dtype=np.float64)  # (1,1,3)
    rgb01 = lab2rgb(lab)[0, 0]  # (3,) float
    rgb01 = np.clip(rgb01, 0.0, 1.0)
    return float(rgb01[0]), float(rgb01[1]), float(rgb01[2])


def lab_to_rgb255(L: float, a: float, b: float) -> Tuple[int, int, int]:
    """
    Lab -> sRGB 8bit (R,G,B) using skimage
    """
    r01, g01, b01 = lab_to_rgb01_skimage(L, a, b)
    R = int(round(r01 * 255.0))
    G = int(round(g01 * 255.0))
    B = int(round(b01 * 255.0))
    R = max(0, min(255, R))
    G = max(0, min(255, G))
    B = max(0, min(255, B))
    return R, G, B


def rgb255_to_hex(R: int, G: int, B: int) -> str:
    R = max(0, min(255, int(R)))
    G = max(0, min(255, int(G)))
    B = max(0, min(255, int(B)))
    return f"#{R:02X}{G:02X}{B:02X}"


def lab_to_hex(L: float, a: float, b: float) -> str:
    R, G, B = lab_to_rgb255(L, a, b)
    return rgb255_to_hex(R, G, B)

def lab_to_hex_and_rgb(L: float, a: float, b: float) -> Tuple[str, int, int, int]:
    """
    戻り値: (hex, R, G, B)
    """
    R, G, B = lab_to_rgb255(L, a, b)
    return rgb255_to_hex(R, G, B), R, G, B

# =========================================================
# 公開関数
# =========================================================

def select_colors_for_brand(
    brand,
    shoe_lab=None,
    bad_items=None,
    csv_path="brand_colors_df.csv",
    return_names: bool = False,
    shoe_color_name: Optional[str] = None,
):
    load_brand_color_schemes(csv_path)

    if bad_items is None:
        bad_items = []

    if _should_suppress_color_prompt(bad_items):
        print("[INFO] suppress color_prompt because bad_items contains background-rank color feature.")
        return None

    brand_key = str(brand).strip().lower()
    palettes = BRAND_COLOR_SCHEMES.get(brand_key)
    if not palettes:
        return None

    if shoe_lab is None:
        raise ValueError("select_colors_for_brand: shoe_lab (L, a, b) が指定されていません。")

    # -------------------------------------------------
    # ① パレット選定（色名含むパレット候補 → その中でΔE最小）
    # -------------------------------------------------
    chosen_palette, primary_idx = _select_palette_by_ciede2000(
        palettes, shoe_lab, shoe_color_name=shoe_color_name
    )
    if (chosen_palette is None) or (primary_idx is None):
        return None

    print(f"[INFO] chosen palette csv_row(df index) = {chosen_palette.csv_row} (0-based)")

    # primary_color は「靴Labに最も近かった色」（デバッグ/情報用に残す）
    primary_color = chosen_palette.colors[primary_idx]

    # -------------------------------------------------
    # ② ★ここが本題：shoe_color_name と同名の色を除外し、残り2色で床/壁を決める
    # -------------------------------------------------
    shoe_idx = _find_color_idx_by_name(chosen_palette, shoe_color_name)

    if shoe_idx is not None:
        shoe_named_color = chosen_palette.colors[shoe_idx]
        # shoe_color_name の色を除外した残り
        remaining = [c for i, c in enumerate(chosen_palette.colors) if i != shoe_idx]

        print(f"[INFO] exclude shoe-named color: idx={shoe_idx}, name={shoe_named_color.name}, L={shoe_named_color.L:.2f}")

        if len(remaining) >= 2:
            # 残り2色（またはそれ以上）から L低=床, L高=壁
            remaining_sorted = sorted(remaining, key=lambda c: c.L)
            floor = remaining_sorted[0]
            wall = remaining_sorted[-1]
        elif len(remaining) == 1:
            # 2色パレット等のフォールバック：残り1色しかないなら床/壁とも同じにする
            floor = remaining[0]
            wall = remaining[0]
        else:
            # 万一残らない場合（ほぼ起きない）：従来の安全策
            floor = primary_color
            wall = primary_color

    else:
        # shoe_color_name がパレット内で見つからない場合は従来ロジックへフォールバック
        print("[INFO] shoe_color_name not found in chosen_palette. fallback to primary-based assignment.")
        remaining = [c for i, c in enumerate(chosen_palette.colors) if i != primary_idx]

        if len(remaining) >= 2:
            remaining_sorted = sorted(remaining, key=lambda c: c.L)
            floor = remaining_sorted[0]
            wall = remaining_sorted[-1]
        elif len(remaining) == 1:
            floor, wall = _assign_floor_wall_from_two(primary_color, remaining[0])
        else:
            floor = primary_color
            wall = primary_color

    # -------------------------------------------------
    # デバッグ表示
    # -------------------------------------------------
    print("=== chosen palette ===")
    for i, c in enumerate(chosen_palette.colors):
        hx, r, g, b = lab_to_hex_and_rgb(c.L, c.a, c.b)
        print(i, c.name, c.L, c.a, c.b, "->", hx, f"(R,G,B)=({r},{g},{b})")

    print(f"[INFO] assigned floor={floor.name} (L={floor.L:.2f}), wall={wall.name} (L={wall.L:.2f})")

    # -------------------------------------------------
    # 返却（primaryはそのまま、floor/wallは上で決めたもの）
    # -------------------------------------------------
    primary_hex, pR, pG, pB = lab_to_hex_and_rgb(primary_color.L, primary_color.a, primary_color.b)
    floor_hex, fR, fG, fB = lab_to_hex_and_rgb(floor.L, floor.a, floor.b) if floor else (None, None, None, None)
    wall_hex, wR, wG, wB = lab_to_hex_and_rgb(wall.L, wall.a, wall.b) if wall else (None, None, None, None)

    result = {
        "brand": chosen_palette.brand,
        "impression": chosen_palette.impression,
        "primary_hex": primary_hex,
        "floor_hex": floor_hex,
        "wall_hex": wall_hex,
        "primary_R": pR, "primary_G": pG, "primary_B": pB,
        "floor_R": fR, "floor_G": fG, "floor_B": fB,
        "wall_R": wR, "wall_G": wG, "wall_B": wB,
    }

    if return_names:
        result.update({
            "primary_color_name": primary_color.name,
            "floor_color_name": floor.name if floor else None,
            "wall_color_name": wall.name if wall else None,
            # デバッグ用（任意）
            "shoe_color_name": shoe_color_name,
            "shoe_color_idx_in_palette": shoe_idx,
        })

    return result
