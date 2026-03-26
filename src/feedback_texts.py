from __future__ import annotations

import re

from color_definitions import color_en_to_ja

COLOR_EN_TO_JA = color_en_to_ja

_COLOR_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])("
    r"yellow[ _-]?green|yellowgreen|red|blue|yellow|green|olive|purple|pink|orange|white|black|gray|grey|brown"
    r")(?![A-Za-z])",
    flags=re.IGNORECASE,
)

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

_BG_REP_COLOR_JP = re.compile(r"背景代表色\s*([１２３123])\s*位", flags=re.IGNORECASE)
_BG_IMG_COLOR_JP = re.compile(r"背景画像色\s*([１２３123])\s*位", flags=re.IGNORECASE)

_BG_REP_COLOR_EN = re.compile(
    r"(?:bg|background).*?(?:rep|representative|dominant|primary).*?col(?:or)?.*?(?:top|rank)?\s*([123])",
    flags=re.IGNORECASE,
)
_BG_IMG_COLOR_EN = re.compile(
    r"(?:bg|background).*?(?:image).*?col(?:or)?.*?(?:top|rank)?\s*([123])",
    flags=re.IGNORECASE,
)


def translate_colors_in_text(text: str) -> str:
    def _norm(key: str) -> str:
        k = key.lower().replace("_", " ").replace("-", " ")
        if k.replace(" ", "") == "yellowgreen":
            return "yellow green"
        return k

    return _COLOR_TOKEN_RE.sub(lambda m: COLOR_EN_TO_JA.get(_norm(m.group(1)), m.group(0)), str(text))


def _digit_123(d: str) -> int | None:
    return {"１": 1, "２": 2, "３": 3, "1": 1, "2": 2, "3": 3}.get(str(d))


def parse_bg_occupancy_rank(feat_name: str) -> int | None:
    s = str(feat_name)
    m = _BG_OCC_JP.search(s)
    if m:
        return _digit_123(m.group(2))
    m = _BG_OCC_EN.search(s) or _BG_OCC_GENERIC.search(s)
    if m:
        try:
            r = int(m.group(1))
            return r if r in (1, 2, 3) else None
        except Exception:
            return None
    return None


def parse_bg_rep_color_rank(feat_name: str) -> int | None:
    s = str(feat_name)
    m = _BG_REP_COLOR_JP.search(s)
    if m:
        return _digit_123(m.group(1))
    m = _BG_REP_COLOR_EN.search(s)
    if m:
        return _digit_123(m.group(1))
    return None


def parse_bg_image_color_rank(feat_name: str) -> int | None:
    s = str(feat_name)
    m = _BG_IMG_COLOR_JP.search(s)
    if m:
        return _digit_123(m.group(1))
    m = _BG_IMG_COLOR_EN.search(s)
    if m:
        return _digit_123(m.group(1))
    return None


def dedupe_group_key(feat_name: str) -> str | None:
    s = str(feat_name)
    if s.startswith("水平角度_"):
        return "angle_horizontal"
    if s.startswith("垂直角度_"):
        return "angle_vertical"
    if s == "角度_その他":
        return "angle_other"
    if parse_bg_occupancy_rank(s) is not None:
        return "bg_occupancy"
    if parse_bg_image_color_rank(s) is not None:
        return "bg_img_color"
    return None


def fixed_headline_for_feature(fname: str, raw_v: float, shoes_top1: str | None = None) -> str:
    name = str(fname)

    if parse_bg_image_color_rank(name) in (1, 2, 3):
        return "背景の色味が靴と合っていない"

    r = parse_bg_occupancy_rank(name)
    if r == 1:
        return "背景が単色すぎる"
    if r in (2, 3):
        return "背景が単色寄り"

    if name.startswith("水平角度_") or name.startswith("垂直角度_") or name == "角度_その他":
        return "撮影角度が不適切"

    try:
        v_bin = int(round(float(raw_v)))
    except Exception:
        v_bin = 0

    if name == "靴の箱の有無":
        return "箱が目立ちすぎる" if v_bin == 1 else "箱が写っていない"

    if name == "類似色フラグ":
        return "背景が靴と同化している" if v_bin == 1 else "統一感が弱い"

    if name == "補色フラグ":
        return "色の主張が強すぎる" if v_bin == 1 else "メリハリが弱い"

    if name in ("背景有彩_靴有彩", "背景有彩_靴無彩", "背景無彩_靴有彩", "背景無彩_靴無彩"):
        return "背景色と靴色のバランスが悪い"

    if name in ("背景色温度_温", "背景色温度_中", "背景色温度_寒"):
        if name == "背景色温度_温":
            return "背景が暖色寄りすぎる" if v_bin == 1 else "背景が寒色寄りすぎる"
        if name == "背景色温度_寒":
            return "背景が寒色寄りすぎる" if v_bin == 1 else "背景が暖色寄りすぎる"
        return "背景色の方向性が曖昧"

    try:
        v = float(raw_v)
    except Exception:
        v = None

    if name == "靴の占有率" and v is not None:
        if v < 0.15:
            return "靴が小さすぎる"
        if v < 0.25:
            return "靴が小さい"
        if v >= 0.75:
            return "靴が大きすぎる"
        if v >= 0.55:
            return "靴が大きめ"
        return "靴サイズのバランス"

    if name == "背景平均明度(L値)" and v is not None:
        if v < 40.0:
            return "背景が暗すぎる"
        if v >= 80.0:
            return "背景が明るすぎる"
        return "背景の明るさ"

    if name == "背景の彩度半径C" and v is not None:
        if v < 5.0:
            return "背景が無彩色すぎる"
        if v >= 50.0:
            return "背景が派手すぎる"
        if v >= 25.0:
            return "背景が派手寄り"
        return "背景の彩度"

    if name == "明度コントラスト(背景-靴)" and v is not None:
        if v < -10.0:
            return "全体的に色が暗い"
        if v < 0.0:
            return "背景側の明度が靴よりも低い"
        if v < 5.0:
            return "背景と靴の明度のメリハリが弱い"
        if v < 12.0:
            return "背景と靴の明度コントラストがやや過剰"
        return "背景と靴の明度コントラストが過剰"

    if name == "彩度コントラスト(背景-靴)" and v is not None:
        if v < 3.0:
            return "彩度のメリハリが弱い"
        if v >= 15.0:
            return "背景が派手すぎる"
        return "色のバランス"

    if name == "水平方向の位置" and v is not None:
        if v < 0.25:
            return "靴が左寄りすぎる"
        if v < 0.50:
            return "靴が左寄り"
        if v >= 0.75:
            return "靴が右寄りすぎる"
        return "水平位置のバランス"

    if name == "垂直方向の位置" and v is not None:
        if v < 0.20:
            return "靴が上寄りすぎる"
        if v >= 0.80:
            return "靴が下寄りすぎる"
        if v >= 0.50:
            return "靴が下寄り"
        return "垂直位置のバランス"

    if name == "中心からの距離" and v is not None:
        if v >= 0.50:
            return "靴が端に寄りすぎる"
        if v >= 0.25:
            return "靴が中央から外れ気味"
        return "中心位置のバランス"

    return str(name)


def _truncate_action(text: str, max_len: int = 34) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    return t if len(t) <= max_len else t[: max_len - 1] + "…"


def fixed_action_for_feature(fname: str, raw_v: float, shoes_top1: str | None = None) -> str:
    name = str(fname)

    r = parse_bg_occupancy_rank(name)
    if r in (1, 2, 3):
        return _truncate_action("背景色の色合いを複数色とする")

    if parse_bg_image_color_rank(name) in (1, 2, 3):
        return _truncate_action("背景色を靴が引き立つ色味に整える")

    try:
        v_bin = int(round(float(raw_v)))
    except Exception:
        v_bin = 0

    if name.startswith("水平角度_"):
        return _truncate_action("水平は時計回りに90°回転させて撮る")

    if name.startswith("垂直角度_"):
        return _truncate_action("斜め上45°（垂直45°）から撮り直す")

    if name == "角度_その他":
        return _truncate_action("水平=時計回り45°/90°, 垂直=45°を目安に撮り直す")

    if name == "靴の箱の有無":
        return _truncate_action("箱は外して靴だけを主役にする" if v_bin == 1 else "付属品（箱/タグ）を整えて一緒に写す")

    if name == "類似色フラグ":
        return _truncate_action("背景色を靴と離れた色にして同化を防ぐ" if v_bin == 1 else "背景色を揃えて統一感を作る")

    if name == "補色フラグ":
        return _truncate_action("背景の彩度を落として色の主張を抑える" if v_bin == 1 else "靴と背景に少し色差をつける")

    if name in ("背景有彩_靴有彩", "背景有彩_靴無彩", "背景無彩_靴有彩", "背景無彩_靴無彩"):
        return _truncate_action("背景は控えめにして靴が目立つ配色にする")

    if name in ("背景色温度_温", "背景色温度_中", "背景色温度_寒"):
        if name == "背景色温度_温":
            return _truncate_action("暖色を弱めて中立寄りの背景にする" if v_bin == 1 else "暖色寄りにして冷たさを減らす")
        if name == "背景色温度_寒":
            return _truncate_action("寒色を弱めて中立寄りの背景にする" if v_bin == 1 else "寒色寄りにして黄ばみを減らす")
        return _truncate_action("背景の色味を中立（白〜薄グレー）に寄せる")

    try:
        v = float(raw_v)
    except Exception:
        v = None

    if name == "靴の占有率" and v is not None:
        if v < 0.25:
            return _truncate_action("靴が画面の6割程度になるまで寄って撮る")
        if v >= 0.55:
            return _truncate_action("少し引いて靴全体が入るように撮る")
        return _truncate_action("靴の大きさを中央で安定させる")

    if name == "背景平均明度(L値)" and v is not None:
        if v < 40.0:
            return _truncate_action("照明を増やし、露出を上げて明るくする")
        if v >= 80.0:
            return _truncate_action("露出を下げて白飛びを抑える")
        return _truncate_action("背景の明るさを均一に整える")

    if name == "背景の彩度半径C" and v is not None:
        if v < 5.0:
            return _truncate_action("背景にわずかな色味を足して単調さを減らす")
        if v >= 50.0:
            return _truncate_action("背景の彩度を下げて靴を主役にする")
        if v >= 25.0:
            return _truncate_action("背景の彩度を少し落として落ち着かせる")
        return _truncate_action("背景色は控えめに整える")

    if name == "明度コントラスト(背景-靴)" and v is not None:
        if v < 0.0:
            return _truncate_action("背景を明るくして靴との明度差を作る")
        if v < 5.0:
            return _truncate_action("影を減らし、メリハリを少し強める")
        if v >= 12.0:
            return _truncate_action("背景の明るさを少し落として眩しさを抑える")
        return _truncate_action("明るさの差を自然に整える")

    if name == "彩度コントラスト(背景-靴)" and v is not None:
        if v < 3.0:
            return _truncate_action("背景の色味を抑え、靴の色を立てる")
        if v >= 15.0:
            return _truncate_action("背景の彩度を下げて派手さを抑える")
        return _truncate_action("色の強さをほどよく整える")

    if name == "水平方向の位置" and v is not None:
        if v < 0.25 or v >= 0.75:
            return _truncate_action("靴を中央に寄せて左右の余白を揃える")
        return _truncate_action("やや右寄りに配置し，視点の終点に位置するように整える")

    if name == "垂直方向の位置" and v is not None:
        if v < 0.20 or v >= 0.80:
            return _truncate_action("靴を中央に寄せて上下の余白を揃える")
        return _truncate_action("上下の位置を中央寄りに整える")

    if name == "中心からの距離" and v is not None:
        if v >= 0.25:
            return _truncate_action("靴を中央へ寄せて安定した構図にする")
        return _truncate_action("中央付近を維持して構図を安定させる")

    return _truncate_action("背景・光・構図をシンプルに整える")
