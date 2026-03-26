from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2
import torch
from skimage.color import rgb2lab, deltaE_ciede2000
from sklearn.cluster import KMeans
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
from color_definitions import basic_colors_lab_lvl1, basic_color_lvl3, level3_to_level1

#RGB値→Lab値に変換する関数
def convert_rgb_to_cielab(image_rgb: np.ndarray) -> np.ndarray:
    """RGB(uint8, 0-255) -> Lab(float64) 形状は画像のまま (H,W,3)"""
    rgb01 = image_rgb.astype(np.float32) / 255.0
    lab = rgb2lab(rgb01)  # L in [0..100], a,b ≈ [-128..127]
    return lab

#maskが0or1のLabピクセルのみを抽出する関数（背景か靴かのピクセルを取り出す関数）
def extract_lab_by_mask(lab_image: np.ndarray, mask: np.ndarray, target_value: int) -> np.ndarray:
    """mask==target_value の Lab ピクセルのみ抽出 -> (N,3)"""
    coords = np.where(mask == target_value)
    if coords[0].size == 0:
        return np.empty((0, 3), dtype=np.float64)
    return lab_image[coords[0], coords[1]]

#Lab値を用いて、L値や彩度半径Cなどを求める関数（extract_lab_by_maskと組み合わせると背景部分のL値なども求められる）
def lab_stats(lab_vals: np.ndarray) -> Dict[str, float]:
    """Lab群から L と 彩度半径C(=sqrt(a^2+b^2)) の平均・標準偏差"""
    if lab_vals is None or len(lab_vals) == 0:
        return {
            "L_mean": np.nan, "L_std": np.nan,
            "C_mean": np.nan, "C_std": np.nan
        }
    L = lab_vals[:, 0].astype(np.float64)
    a = lab_vals[:, 1].astype(np.float64)
    b = lab_vals[:, 2].astype(np.float64)
    C = np.sqrt(a * a + b * b)
    return {
        "L_mean": float(np.mean(L)),
        "L_std" : float(np.std(L)),
        "C_mean": float(np.mean(C)),
        "C_std" : float(np.std(C)),
    }

#任意のLab値と定義してあるレベル3のLab値とのCIEDE2000距離を一括計算、N本の距離配列を返す関数
def deltaE00_one_to_many(lab: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """
    1対多 ΔE2000
    lab:(3,), refs:(N,3) -> (N,)
    """
    lab = np.asarray(lab, dtype=np.float64).reshape(1, 1, 3)
    refs = np.asarray(refs, dtype=np.float64).reshape(-1, 1, 3)
    lab_tiled = np.tile(lab, (refs.shape[0], 1, 1))
    return deltaE_ciede2000(lab_tiled, refs).reshape(-1)

def neutral_override_lab_to_level1(
    lab_vec: np.ndarray,
    c_thresh: float = 5.0,
    white_L: float = 82.0,
    black_L: float = 25.0,
) -> Optional[str]:
    """
    Lab値が「ほぼ無彩色」のときに、Level-1の white / gray / black を
    閾値ベースで優先的に決めるヘルパー。

    - 彩度半径 C = sqrt(a^2 + b^2) が c_thresh 未満 → 無彩色扱い
    - その上で L によって white / gray / black を決定
    """
    L = float(lab_vec[0])
    a = float(lab_vec[1])
    b = float(lab_vec[2])
    C = float(np.sqrt(a * a + b * b))

    # 有彩色なら None（通常ルートに任せる）
    if C >= c_thresh:
        return None

    # 無彩色領域：L の値だけで白/グレー/黒を決める
    if L >= white_L:
        return "white"
    elif L <= black_L:
        return "black"
    else:
        return "gray"

#最近傍色名、Lab値を返す関数
def nearest_level3_name(lab_vec: np.ndarray) -> Tuple[str, np.ndarray, float]:
    """
    1色Labに最も近い Level-3 の (name, lab, ΔE) を返す
    """
    names = list(basic_color_lvl3.keys())
    refs = np.array([basic_color_lvl3[n] for n in names], dtype=np.float64)
    d = deltaE00_one_to_many(lab_vec, refs)
    j = int(np.argmin(d))
    return names[j], refs[j], float(d[j])

# -----------------------------
# KMeans（背景Labのクラスタ中心→Level1へロールアップ or Lab中心返却）
# -----------------------------
def kmeans_background_level1_rollup(
    mask_2d: np.ndarray,
    lab_img: np.ndarray,
    k: int = 5,
    quantize_step: Optional[float] = None,
    unique_cap: int = 800_000,
    random_state: int = 42,
) -> List[Tuple[str, float]]:
    """
    背景(Lab)をユニーク＋重み付きKMeans(k) → centerをLevel-3最近傍→Level-1へロールアップ
    戻り値: [(lvl1_name, share), ...] shareは降順
    """
    # 背景抽出
    bg_idx = (mask_2d == 0)
    bg_lab = lab_img[bg_idx]  # (N_bg,3)
    if bg_lab.size == 0:
        return []

    # 量子化でユニークを増やす（速度用オプション）
    proc = bg_lab
    if quantize_step is not None and quantize_step > 0:
        proc = np.round(proc / quantize_step) * quantize_step

    uniq, counts = np.unique(proc, axis=0, return_counts=True)

    # 多すぎる場合は重み付きサンプリング
    if uniq.shape[0] > unique_cap:
        rng = np.random.default_rng(random_state)
        probs = counts / counts.sum()
        sel = rng.choice(uniq.shape[0], size=unique_cap, replace=False, p=probs)
        uniq, counts = uniq[sel], counts[sel]

    kk = int(min(k, max(1, uniq.shape[0])))
    kmeans = KMeans(n_clusters=kk, random_state=random_state, n_init=10)
    kmeans.fit(uniq, sample_weight=counts)
    centers = kmeans.cluster_centers_

    # 厳密シェア（ユニーク→中心へ最近傍割当、重み合算）
    d2 = np.sum((uniq[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    assign = np.argmin(d2, axis=1)  # (N_uniq,)
    cnt = np.bincount(assign, weights=counts.astype(np.float64), minlength=kk)
    shares = cnt / cnt.sum()

    # 各centerをLevel-3最近傍→Level-1へマップ
    lvl1_names_mapped: List[str] = []
    for c in centers:
        lv3_name, _, _ = nearest_level3_name(c)
        lv1 = level3_to_level1.get(lv3_name)
        if lv1 is None:
            # フォールバック: Level-1代表Lab群の最近傍
            lv1_names = list(basic_colors_lab_lvl1.keys())
            lv1_refs = np.array([basic_colors_lab_lvl1[n] for n in lv1_names], dtype=np.float64)
            j = int(np.argmin(deltaE00_one_to_many(c, lv1_refs)))
            lv1 = lv1_names[j]
        lvl1_names_mapped.append(lv1)

    # Level-1で集約
    rollup: Dict[str, float] = {}
    for lv1, s in zip(lvl1_names_mapped, shares):
        rollup[lv1] = rollup.get(lv1, 0.0) + float(s)

    # share降順で返却
    return sorted(rollup.items(), key=lambda x: -x[1])


def kmeans_background_lab_centers(
    mask_2d: np.ndarray,
    lab_img: np.ndarray,
    k: int = 3,
    quantize_step: Optional[float] = None,
    unique_cap: int = 800_000,
    random_state: int = 42,
) -> List[Tuple[float, float, float]]:
    """
    背景(Lab)をユニーク＋重み付きKMeans(k) → クラスタ中心Labを share降順に並べて返す
    戻り値: [(L,a,b), ...] （最大k件）
    """
    bg_idx = (mask_2d == 0)
    bg_lab = lab_img[bg_idx]
    if bg_lab.size == 0:
        return []

    proc = bg_lab
    if quantize_step is not None and quantize_step > 0:
        proc = np.round(proc / quantize_step) * quantize_step

    uniq, counts = np.unique(proc, axis=0, return_counts=True)

    if uniq.shape[0] > unique_cap:
        rng = np.random.default_rng(random_state)
        probs = counts / counts.sum()
        sel = rng.choice(uniq.shape[0], size=unique_cap, replace=False, p=probs)
        uniq, counts = uniq[sel], counts[sel]

    kk = int(min(k, max(1, uniq.shape[0])))
    kmeans = KMeans(n_clusters=kk, random_state=random_state, n_init=10)
    kmeans.fit(uniq, sample_weight=counts)
    centers = kmeans.cluster_centers_

    # 厳密shareで降順並べ替え
    d2 = np.sum((uniq[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    assign = np.argmin(d2, axis=1)
    cnt = np.bincount(assign, weights=counts.astype(np.float64), minlength=kk)
    shares = cnt / cnt.sum()
    order = np.argsort(-shares)
    centers_sorted = centers[order]
    return [tuple(map(float, c)) for c in centers_sorted]
def kmeans_shoes_lab_centers(
    sh_lab: np.ndarray,
    k: int = 3,
    quantize_step: Optional[float] = None,
    unique_cap: int = 800_000,
    random_state: int = 42,
) -> List[Tuple[float, float, float]]:
    """
    靴(前景)Labピクセルに KMeans(k) をかけて、
    クラスタ中心Labを「占有率share降順」に並べて返す
    戻り値: [(L,a,b), ...] （最大k件）
    """
    if sh_lab is None or sh_lab.size == 0:
        return []

    proc = sh_lab
    # 必要なら量子化（背景と同様のオプション）
    if quantize_step is not None and quantize_step > 0:
        proc = np.round(proc / quantize_step) * quantize_step

    # ユニーク + カウント（重み）
    uniq, counts = np.unique(proc, axis=0, return_counts=True)

    # サンプル数が多すぎる場合は、重み付きに間引き
    if uniq.shape[0] > unique_cap:
        rng = np.random.default_rng(random_state)
        probs = counts / counts.sum()
        sel = rng.choice(uniq.shape[0], size=unique_cap, replace=False, p=probs)
        uniq, counts = uniq[sel], counts[sel]

    kk = int(min(k, max(1, uniq.shape[0])))
    kmeans = KMeans(n_clusters=kk, random_state=random_state, n_init=10)
    kmeans.fit(uniq, sample_weight=counts)

    centers = kmeans.cluster_centers_

    # 厳密 share に基づき並べ替え
    d2 = np.sum((uniq[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    assign = np.argmin(d2, axis=1)
    cnt = np.bincount(assign, weights=counts.astype(np.float64), minlength=kk)
    shares = cnt / cnt.sum()

    order = np.argsort(-shares)  # 降順
    centers_sorted = centers[order]

    return [tuple(map(float, c)) for c in centers_sorted]


# -----------------------------
# YOLO / SAM モデル
# -----------------------------
@dataclass
class Models:
    yolo: YOLO
    predictor: SamPredictor


def load_models(yolo_weights_path: str, sam_checkpoint_path: str, sam_model_type: str = "vit_h",
                device: Optional[str] = None) -> Models:
    """YOLO / SAM を初期化（1回だけ呼ぶ）"""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(yolo_weights_path)
    sam = sam_model_registry[sam_model_type](checkpoint=sam_checkpoint_path).to(device)
    predictor = SamPredictor(sam)
    return Models(yolo=yolo, predictor=predictor)


# -----------------------------
# SAM 補助（前景/背景のクリック生成 & マスク選択）
# -----------------------------
def generate_background_points(box_xyxy: List[int], image_shape: Tuple[int, int, int], margin: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    YOLO boxの周辺に背景点を打つ（上/下/左/右）
    返: (points[N,2], labels[N]) ※背景=0
    """
    x_min, y_min, x_max, y_max = map(int, box_xyxy)
    H, W = image_shape[:2]
    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2

    pts = np.array([
        [cx, max(y_min - margin, 0)],      # 上
        [cx, min(y_max + margin, H - 1)],  # 下
        [max(x_min - margin, 0), cy],      # 左
        [min(x_max + margin, W - 1), cy],  # 右
    ], dtype=np.int32)
    lbls = np.zeros((pts.shape[0],), dtype=np.int32)  # 背景=0
    return pts, lbls

def generate_prompt_points(
    box_xyxy: List[int],
    image_shape: Tuple[int, int, int],
    margin: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    x_min, y_min, x_max, y_max = map(int, box_xyxy)
    H, W = image_shape[:2]
    cx = int((x_min + x_max) // 2)
    cy = int((y_min + y_max) // 2)

    # 前景(靴)点：bbox中心（最低1点）
    fg_pts = np.array([[cx, cy]], dtype=np.int32)
    fg_lbl = np.array([1], dtype=np.int32)

    # 背景点：箱の上下左右（既存ロジック）
    bg_pts, bg_lbl = generate_background_points(box_xyxy, image_shape, margin=margin)

    pts = np.vstack([fg_pts, bg_pts])
    lbls = np.concatenate([fg_lbl, bg_lbl])
    return pts, lbls



def pick_mask_weighted(masks: np.ndarray, scores: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    SAM の複数maskから「スコアと面積の重み付き合成」で最良を選択
    """
    best_idx = -1
    best_val = -1.0
    total = masks[0].size
    for i, (m, s) in enumerate(zip(masks, scores)):
        area = float(m.sum()) / float(total)
        val = alpha * float(s) + (1.0 - alpha) * area
        if val > best_val:
            best_val = val
            best_idx = i
    return masks[best_idx]


# -----------------------------
# 背景/靴のLevel-1色ラベル化（投票）
# -----------------------------
def level1_histogram(lab_vals: np.ndarray) -> Dict[str, int]:
    """
    ピクセル毎にLevel-3最近傍→Level-1へ変換してカウント。
    無彩色 (white / gray / black) っぽい Lab は、
    ΔE ではなく閾値ベースで優先的に判定する。
    """
    if lab_vals is None or len(lab_vals) == 0:
        return {}

    lvl3_names = list(basic_color_lvl3.keys())
    lvl3_refs = np.array([basic_color_lvl3[n] for n in lvl3_names], dtype=np.float64)

    lvl1_names = list(basic_colors_lab_lvl1.keys())
    lvl1_refs = np.array([basic_colors_lab_lvl1[n] for n in lvl1_names], dtype=np.float64)

    counts: Dict[str, int] = {}
    for v in lab_vals:
        # ① まず Lab の閾値で white/gray/black を決められないかチェック
        override = neutral_override_lab_to_level1(v)
        if override is not None and override in basic_colors_lab_lvl1:
            lv1 = override
        else:
            # ② 通常ルート: Level-3 最近傍 → Level-1 へマップ
            j = int(np.argmin(deltaE00_one_to_many(v, lvl3_refs)))
            lv3 = lvl3_names[j]
            lv1 = level3_to_level1.get(lv3)
            if lv1 is None:
                # フォールバック: Level-1代表色に直接最近傍
                jj = int(np.argmin(deltaE00_one_to_many(v, lvl1_refs)))
                lv1 = lvl1_names[jj]

        counts[lv1] = counts.get(lv1, 0) + 1

    return counts




# -----------------------------
# メイン: 1画像解析
# -----------------------------
def analyse_one_image(
    img_path: str,
    models: Models,
    conf_thresh: float = 0.20,
    iou_thresh: float = 0.60,
    k_for_level1: int = 5,
    k_for_lab_peaks: int = 3,
    quantize_step: Optional[float] = None,
    unique_cap: int = 800_000,
    random_state: int = 42,
) -> Optional[Dict[str, object]]:
    """
    画像1枚を解析して dict を返却

    返却項目:
      - background_top1/2/3, *_share (Level-1, share合計=1.0基準)
      - shoes_top1, shoes_top1_share (Level-1, 投票比)
      - shoes_ratio（=mask==1 の画素率）
      - bg_L_mean, bg_C_mean, sh_L_mean, sh_C_mean（+それぞれのstd）
      - x_center_norm, y_center_norm（靴の矩形中心の正規化座標）
      - d_from_center_norm（画像中心からの距離の正規化[0..1]）
      - shoe_bbox_xyxy（[x0,y0,x1,y1]）
      - kmeans3_centers_lab（背景の代表3峰Lab: [(L,a,b),...]）

    戻り値: dict / 検出失敗などは None
    """
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        print(f"{os.path.basename(img_path)}: 読み込み失敗")
        return None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lab_img = convert_rgb_to_cielab(rgb)

    # --- YOLO 検出 ---
    res = models.yolo(str(img_path), conf=conf_thresh, iou=iou_thresh, save=False)
    if len(res[0].boxes) == 0:
        print(f"{os.path.basename(img_path)}: 靴が検出できずスキップ")
        return None

    # 最良Box
    best_box = None
    best_conf = -1.0
    for d in res[0].boxes:
        c = float(d.conf[0])
        if c > best_conf:
            best_conf = c
            x0, y0, x1, y1 = map(int, d.xyxy[0])
            best_box = [x0, y0, x1, y1]

    # --- SAM マスク生成（背景点） ---
    models.predictor.set_image(rgb)
    pts, lbls = generate_prompt_points(best_box, rgb.shape)
    masks, scores, _ = models.predictor.predict(
        point_coords=pts,
        point_labels=lbls,
        box=np.array(best_box)[None],
        multimask_output=True
    )
    mask = pick_mask_weighted(masks, scores)  # bool (H,W)
    mask = mask.astype(np.uint8)  # 1=靴, 0=背景（点指定が背景なのでSAM出力が逆の場合は適宜反転を検討）
    shoes_ratio = float(mask.sum() / mask.size)

    # --- 位置特徴（矩形中心の正規化座標 & 中心距離） ---
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = best_box
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    x_center_norm = float(np.clip(cx / W, 0.0, 1.0))
    y_center_norm = float(np.clip(cy / H, 0.0, 1.0))
    d = float(np.hypot(x_center_norm - 0.5, y_center_norm - 0.5))
    dmax = float(np.hypot(0.5, 0.5))
    d_from_center_norm = d / dmax

    # --- 背景/靴Lab抽出 ---
    bg_lab = extract_lab_by_mask(lab_img, mask, target_value=0)
    sh_lab = extract_lab_by_mask(lab_img, mask, target_value=1)
    print("lab_img shape:", lab_img.shape)
    print("mask shape:", mask.shape)

    # --- 統計（L/C） & 背景エッジ密度 ---
    bg_stats = lab_stats(bg_lab)
    sh_stats = lab_stats(sh_lab)

    # --- 靴: KMeans(3)でLab代表峰を計算 ---
    shoes_kmeans3_centers_lab = kmeans_shoes_lab_centers(
        sh_lab=sh_lab,
        k=k_for_lab_peaks,
        quantize_step=quantize_step,
        unique_cap=unique_cap,
        random_state=random_state
    )
    if len(shoes_kmeans3_centers_lab) > 0:
        shoes_kmeans_top1_lab = shoes_kmeans3_centers_lab[0]  # (L,a,b)

    else:
        shoes_kmeans_top1_lab = None


    # --- 背景: KMeans(5)でLevel-1ロールアップ ---
    lvl1_rollup = kmeans_background_level1_rollup(
        mask_2d=mask, lab_img=lab_img,
        k=k_for_level1, quantize_step=quantize_step,
        unique_cap=unique_cap, random_state=random_state
    )
    # Top3（欠けはNone/0で埋める）
    def _get_top3(items: List[Tuple[str, float]]) -> List[Tuple[Optional[str], float]]:
        out: List[Tuple[Optional[str], float]] = []
        for i in range(3):
            if i < len(items):
                out.append((items[i][0], float(items[i][1])))
            else:
                out.append((None, 0.0))
        return out

    bg_top3 = _get_top3(lvl1_rollup)

    # --- 背景: KMeans(3)でLab代表峰 ---
    kmeans3_centers_lab = kmeans_background_lab_centers(
        mask_2d=mask, lab_img=lab_img,
        k=k_for_lab_peaks, quantize_step=quantize_step,
        unique_cap=unique_cap, random_state=random_state
    )

     # --- 靴: Level-1 投票でトップ1 ---
    sh_hist = level1_histogram(sh_lab)
    if len(sh_hist) == 0:
        shoes_top1, shoes_top1_share = (None, 0.0)
    else:
        total = float(sum(sh_hist.values()))
        shoes_top1, cnt = max(sh_hist.items(), key=lambda x: x[1])
        shoes_top1_share = float(cnt) / total if total > 0 else 0.0

    # --- 返却 ---
    return {
        "filename": os.path.basename(img_path),

        # 背景代表色 Top3（Level-1）
        "background_top1": bg_top3[0][0],
        "background_top1_share": bg_top3[0][1],
        "background_top2": bg_top3[1][0],
        "background_top2_share": bg_top3[1][1],
        "background_top3": bg_top3[2][0],
        "background_top3_share": bg_top3[2][1],

        # 靴の色 Top1（Level-1）
        "shoes_top1": shoes_top1,
        "shoes_top1_share": shoes_top1_share,
        "shoes_top1_lab": shoes_kmeans_top1_lab,  # (L,a,b) or None

        # 靴の領域
        "shoe_bbox_xyxy": best_box,      # [x0,y0,x1,y1]
        "shoes_ratio": shoes_ratio,      # 画素比

        # 明度L / 彩度半径C の平均・分散
        "bg_L_mean": bg_stats["L_mean"],
        "bg_L_std":  bg_stats["L_std"],
        "bg_C_mean": bg_stats["C_mean"],
        "bg_C_std":  bg_stats["C_std"],
        "sh_L_mean": sh_stats["L_mean"],
        "sh_L_std":  sh_stats["L_std"],
        "sh_C_mean": sh_stats["C_mean"],
        "sh_C_std":  sh_stats["C_std"],

        # 位置
        "x_center_norm": x_center_norm,
        "y_center_norm": y_center_norm,
        "d_from_center_norm": d_from_center_norm,

        # KMeans(3) のLab代表峰
        "kmeans3_centers_lab": kmeans3_centers_lab,
        
        # === INSERT MARK: return mask (0=背景,1=靴) ===
        "mask": mask.astype(np.uint8)  # shape=(H,W), values in {0,1}
    }

