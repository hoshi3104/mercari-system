# prompt_rules.py
from __future__ import annotations
from typing import Dict, List, Any, Tuple, Optional

PROMPT_RULES: Dict[str, Dict[int, str]] = {}
RANGE_RULES: Dict[str, List[Tuple[float, float, str]]] = {}

SIMILAR_COLOR_FLAG = "類似色フラグ"
COMPLEMENT_COLOR_FLAG = "補色フラグ"

SIMILAR_COLOR_MAP: Dict[str, List[str]] = {
    "Pink": ["Brown", "Orange", "Red"],
    "Red": ["Brown", "Orange", "Pink"],
    "Brown": ["Orange", "Pink", "Red"],
    "Orange": ["Brown", "Yellow", "Pink", "Red"],
    "Yellow": ["Orange", "Yellow green"],
    "Yellow green": ["Green", "Olive", "Yellow"],
    "Olive": ["Green", "Yellow green"],
    "Green": ["Olive", "Yellow green"],
    "Blue": ["Purple"],
    "Purple": ["Blue"],
}

COMPLEMENT_COLOR_MAP: Dict[str, List[str]] = {
    "Pink": ["Green"],
    "Red": ["Green"],
    "Brown": ["Green"],
    "Orange": ["Blue"],
    "Yellow": ["Purple"],
    "Yellow green": ["Purple"],
    "Olive": ["Purple"],
    "Green": ["Pink"],
    "Blue": ["Yellow"],
    "Purple": ["Yellow green"],
}

# =========================================================
# 背景色温度グルーピング
# =========================================================

BG_TEMP_WARM_FEATURE = "背景色温度_温"
BG_TEMP_MID_FEATURE = "背景色温度_中"
BG_TEMP_COOL_FEATURE = "背景色温度_寒"

TEMP_COLOR_GROUPS: Dict[str, List[str]] = {
    "warm": ["Pink", "Red", "Orange", "Yellow", "Brown"],
    "mid": ["Yellow green", "Green", "Olive", "Purple"],
    "cool": ["Blue", "White", "Black", "Gray"],
}

COLOR_TO_TEMP: Dict[str, str] = {
    c: group for group, colors in TEMP_COLOR_GROUPS.items() for c in colors
}


for fname in (BG_TEMP_WARM_FEATURE, BG_TEMP_MID_FEATURE, BG_TEMP_COOL_FEATURE):
    PROMPT_RULES.setdefault(fname, {})
    PROMPT_RULES[fname].setdefault(0, "")
    PROMPT_RULES[fname].setdefault(1, "")


def _set(name: str, value: int, text: str) -> None:
    if value not in (0, 1):
        raise ValueError("value は 0 または 1 を想定しています。")
    PROMPT_RULES.setdefault(name, {})
    PROMPT_RULES[name][value] = text


def _set_range(name: str, min_v: float, max_v: float, text: str) -> None:
    """連続値用ルール登録: min_v <= x < max_v のとき text を出す。"""
    RANGE_RULES.setdefault(name, []).append((min_v, max_v, text))


# =========================================================
# 背景色温度フラグ用ヘルパ
# =========================================================

def _build_bg_temp_prompt(
    fname: str,
    v_bin: int,
    shoes_top1: Optional[str],
) -> str:
    """
    背景色温度_温/中/寒 のフラグが「売れにくい要素」として渡されたときに、
    靴色(shoes_top1)との関係も踏まえて動的に提案文を生成する。
    """
    shoe_temp = COLOR_TO_TEMP.get(shoes_top1) if shoes_top1 else None

    # ----------------- 温 -----------------
    if fname == BG_TEMP_WARM_FEATURE:
        if v_bin == 1:
            # 暖色背景が「悪い」と出たケース
            if shoe_temp == "warm":
                return (
                    "- 背景と靴がどちらも暖色系で同化しており商品が埋もれて見えるため、"
                    "背景は白やグレーなど寒色寄りの無彩色に変更し、靴の色を主役として際立たせること. \n"
                )
            else:
                return (
                    "- 背景の暖色が強く画面全体が重い印象になっているため、"
                    "背景を白や薄いグレーなど落ち着いた無彩色に切り替え、靴に視線が集まるようにすること．\n"
                )
        else:
            # 暖色背景が不足していること自体が「悪い」と出たケース
            if shoe_temp in ("warm", "mid"):
                return (
                    "- 親しみや温かみを伝えるため、"
                    "ピンク・オレンジ・イエローなどの暖色系を背景にごく薄く取り入れ、"
                    "靴の印象と調和した柔らかい雰囲気をつくること．\n"
                )
            else:
                return (
                    "- 無機質な印象を和らげるため、"
                    "背景にほんのり暖色系の光やグラデーションを加え、"
                    "全体を親しみやすいトーンに整えること．\n"
                )

    # ----------------- 中 -----------------
    if fname == BG_TEMP_MID_FEATURE:
        if v_bin == 1:
            # 中間色背景が「悪い」＝ぼやけやすいケース
            return (
                "- 背景が中間色に寄り過ぎて印象があいまいになっているため、"
                "白・グレーなど無彩色、もしくは靴色と相性の良い暖色または寒色に寄せて、"
                "世界観とコントラストを明確にすること．\n"
            )
        else:
            # 中間色が無く極端になっていることが「悪い」
            return (
                "- 背景の色味が極端で違和感につながっているため、"
                "黄緑・オリーブなど中間的な色味や自然なトーンを少し加え、"
                "落ち着きと信頼感のある印象に整えること．\n"
            )

    # ----------------- 寒 -----------------
    if fname == BG_TEMP_COOL_FEATURE:
        if v_bin == 1:
            # 寒色背景が「悪い」
            if shoe_temp == "cool":
                return (
                    "- 背景と靴がどちらも寒色系で冷たく無機質な印象が強くなっているため、"
                    "白やグレーをベースに、わずかに暖色の光や小物を加えてバランスを取り、"
                    "冷たさを和らげつつ靴を際立たせること．\n"
                )
            else:
                return (
                    "- 背景が寒色系に偏り過ぎて冷たい印象になっているため、"
                    "白やベージュなど柔らかい無彩色に調整し、靴の色味が自然に映えるようにすること．\n"
                )
        else:
            # 寒色成分が不足していることが「悪い」
            return (
                "- 清潔感やスタイリッシュさを強調するため、"
                "背景に白・グレー・淡いブルーなどの寒色系を取り入れ、"
                "すっきりとした印象で靴を際立たせること．\n"
            )

    return ""


# =====================================================================
# 角度特徴に対するルール定義
# =====================================================================

H_ANGLE_FEATURES = [
    "水平角度_0",
    "水平角度_45",
    "水平角度_90",
    "水平角度_135",
    "水平角度_180",
    "水平角度_m45",
    "水平角度_m90",
    "水平角度_m135",
]

V_ANGLE_FEATURES = [
    "垂直角度_0",
    "垂直角度_45",
    "垂直角度_90",
]

ANGLE_OTHER = "角度_その他"

# 全パターン初期化
for fname in H_ANGLE_FEATURES + V_ANGLE_FEATURES + [ANGLE_OTHER]:
    PROMPT_RULES.setdefault(fname, {})
    PROMPT_RULES[fname].setdefault(0, "")
    PROMPT_RULES[fname].setdefault(1, "")

for fname in H_ANGLE_FEATURES:
    angle_token = fname.split("_", 1)[1]

    if angle_token.startswith("m"):
        direction = "反時計回り（画面から見て右方向）"
        deg = angle_token[1:]
    else:
        direction = "時計回り（画面から見て左方向）"
        deg = angle_token

    if deg == "0":
        direction_phrase = "正面（0度）に向けた"
    else:
        direction_phrase = f"水平方向・{direction}##{deg}##度回転させた"

    _set(
        fname,
        0,
        (
            f"- 靴のつま先を0度とした基準から、靴の向きを##{direction_phrase}##構図にし、"
            f"2足の靴を写すこと．\n"
        ),
    )

    if fname != "水平角度_90":
        _set(
            fname,
            1,
            (
                "- 現在の靴の向きは購入意欲につながりにくいため、まず箱を真横90度に回転（長方形の長い部分のみが見える形）させ"
                "靴のつま先を0度とした基準から水平方向・時計回り（画面から見て左方向）に##90度##（靴の横部分がよく見える角度）回転させた構図に変更し、"
                "2足の靴をわかりやすく撮影すること.\n"
            ),
        )

for fname in V_ANGLE_FEATURES:
    angle_token = fname.split("_", 1)[1]
    deg_str = angle_token

    _set(
        fname,
        0,
        (
            f"- 地面と平行な角度を0度とした基準から、靴を垂直方向に上方向{deg_str}度で撮影した構図とし、"
            f"2足の靴を写すこと．\n"
        ),
    )

for fname in V_ANGLE_FEATURES:
    if fname == "垂直角度_45":
        continue
    _set(
        fname,
        1,
        (
            "- 現在の縦方向の撮影角度では靴の魅力が伝わりにくいため、"
            "地面と平行な視点を0度とした基準からカメラを上方向に45度傾けた俯瞰アングルで、"
            "2足の靴を撮影すること．\n"
        ),
    )

_set(
    ANGLE_OTHER,
    1,
    (
        "- 靴の角度が不自然または分かりにくいため、"
        "水平方向は左方向へ90度、垂直方向は上方向へ45度とした、"
        "標準的で見やすい構図で2足の靴を撮影すること．\n"
    ),
)

# =====================================================================
# 背景色 × 靴色 のルール定義
# =====================================================================

BASE_BG_NEUTRAL_COLOR_SHOES = (
    "- 背景は白や薄いグレーなどの無彩色とし、"
    "靴本来のカラーがはっきり伝わるように2足の靴を主役として配置すること．\n"
)

COLOR_COMBO_FEATURES = [
    "背景有彩_靴有彩",
    "背景有彩_靴無彩",
    "背景無彩_靴有彩",
    "背景無彩_靴無彩",
]
for fname in COLOR_COMBO_FEATURES:
    PROMPT_RULES.setdefault(fname, {})
    PROMPT_RULES[fname].setdefault(0, "")
    PROMPT_RULES[fname].setdefault(1, "")

_set("背景無彩_靴有彩", 0, BASE_BG_NEUTRAL_COLOR_SHOES)

_set(
    "背景有彩_靴有彩",
    1,
    (
        "背景と靴の両方に有彩色が使われており靴が埋もれて見えるため、"
        "背景を白や薄いグレーなど無彩色に変更し、靴の色が主役になるようにすること。"
    ),
)

_set(
    "背景有彩_靴無彩",
    1,
    (
        "靴が無彩色で背景だけが目立っているため、"
        "背景を白や薄いグレーなど無彩色に変更し、靴の形や質感がしっかり伝わる構図にすること。"
    ),
)

_set(
    "背景無彩_靴無彩",
    1,
    (
        "背景と靴のどちらも無彩色で印象が弱いため、"
        "光の当て方や配置を工夫して靴の立体感と陰影を強調し、主役として認識しやすくすること。"
    ),
)

# =====================================================================
# 靴占有率, 背景明度, 彩度, コントラスト, 位置 などのレンジルール
# （元コードそのまま）
# =====================================================================

SHOE_OCC_FEATURE = "靴の占有率"

_set_range(
    SHOE_OCC_FEATURE,
    0.0,
    0.15,
    (
        "- 画像内で靴が非常に小さく表示されており、商品の詳細が伝わりにくいため、"
        "撮影距離を調整して、靴が画像全体の30〜50%程度を占めるように大きく写すこと．\n"
    ),
)

_set_range(
    SHOE_OCC_FEATURE,
    0.15,
    0.25,
    (
        "- 靴の表示サイズがやや小さく印象が弱いため、"
        "もう一歩近づいて撮影し、靴がより大きく見える構図にすること．\n"
    ),
)

_set_range(
    SHOE_OCC_FEATURE,
    0.55,
    0.75,
    (
        "- 靴が画面内でやや大きく、余白が少ないため、"
        "少し引きの構図にして上下左右に余白を持たせ、靴全体の形が分かるように撮影すること．\n"
    ),
)

_set_range(
    SHOE_OCC_FEATURE,
    0.75,
    1.01,
    (
        "- 靴が画面いっぱいに大きく写り過ぎて一部が切れて見える可能性があるため、"
        "カメラとの距離を離し、靴全体が余裕を持って収まる構図にすること．\n"
    ),
)

BG_L_FEATURE = "背景平均明度(L値)"

_set_range(
    BG_L_FEATURE,
    0.0,
    40.0,
    (
        "- 背景全体が暗く沈んで見えるため、"
        "背景の明度を挙げ，画像の全体の印象を明るくすること．\n"
    ),
)

_set_range(
    BG_L_FEATURE,
    80.0,
    101.0,
    (
        "- 背景が明るすぎて白飛び気味になりやすいため、"
        "露出や全体の明度を下げるのではなく、"
        "指定背景色を基準に「純白を避けたオフホワイト/ライトグレー（わずかに色味のある淡色）」へ置き換えて白っぽさを抑えること．\n"
        "- “背景だけ”が眩しくならないトーンにし、靴の色と輪郭が自然に読み取れる背景に整えること．\n"
    ),
)

BG_CHROMA_FEATURE = "背景の彩度半径C"

_set_range(
    BG_CHROMA_FEATURE,
    0.0,
    5.0,
    (
        "- 背景の彩度がほぼゼロで全体の印象が弱く、靴とのメリハリが出ていないため、"
        "靴の色と調和する色味を背景に加え、商品が自然に引き立つように調整すること．\n"
    ),
)

_set_range(
    BG_CHROMA_FEATURE,
    25.0,
    50.0,
    (
        "- 背景の色味がやや強く、靴と視線を取り合っている可能性があるため、"
        "背景の彩度を少し下げるか、白・グレーなどの落ち着いた色味に近づけて、靴を主役として見せること．\n"
    ),
)

_set_range(
    BG_CHROMA_FEATURE,
    50.0,
    999.0,
    (
        "- 背景の彩度が非常に高く、画面が派手になり過ぎて靴の印象が弱まっているため、"
        "背景の色を大幅に抑えて白や薄いグレーなど低彩度の色に変更し、靴が最も目立つ構図にすること．\n"
    ),
)

BRIGHTNESS_CONTRAST_FEATURE = "明度コントラスト(背景-靴)"

_set_range(
    BRIGHTNESS_CONTRAST_FEATURE,
    -999.0,
    -10.0,
    (
        "- 背景が靴より大幅に暗く、画面が沈んで見えるため、"
        "指定した背景色の色相は維持したまま“ワントーン〜ツートーン明るい同系色”に置き換え、"
        "低照度・黒つぶれ感を避けること．"
        "（露出を下げて暗くするのではなく、背景色のトーン設計で明暗差を整える）\n"
        "- 影は硬く濃くしすぎず、柔らかい陰影で靴の輪郭が読み取れる背景にすること．\n"
    ),
)

_set_range(
    BRIGHTNESS_CONTRAST_FEATURE,
    -10.0,
    0.0,
    (
        "- 背景が靴よりやや暗く、暗側に寄ったコントラストになっているため、"
        "指定背景色を基準に“少しだけ明るい同系色トーン”へ寄せ、"
        "暗さで引き立てるのではなく自然な明暗差で商品を浮かせること．\n"
        "- 画面全体を暗くする調整は行わず、背景色のトーン（明度/彩度の微調整）で整えること．\n"
    ),
)

_set_range(
    BRIGHTNESS_CONTRAST_FEATURE,
    0.0,
    5.0,
    (
        "- 背景と靴の明るさが近くメリハリが弱いため、"
        "指定背景色の範囲内で“靴より半トーン〜1トーン明るい”背景トーンにし、"
        "輪郭が自然に出る程度の明暗差を作ること．\n"
        "- 露出を上げ下げして印象を変えるのではなく、背景色のトーン差でコントラストを確保すること．\n"
    ),
)

_set_range(
    BRIGHTNESS_CONTRAST_FEATURE,
    5.0,
    12.0,
    (
        "- 背景が靴より明るく、白っぽさが出やすい一方で、全体を暗くすると印象が悪化するため、"
        "背景は“純白寄り”を避け、指定背景色をベースに「オフホワイト/ライトグレー寄り（うっすら色味のある白）」へ置き換えること．\n"
        "- 明度を下げて暗くするのではなく、白飛びしにくい“ニュアンスのある淡色”で質感と輪郭を残すこと．\n"
    ),
)

_set_range(
    BRIGHTNESS_CONTRAST_FEATURE,
    12.0,
    999.0,
    (
        "- 背景が靴より大幅に明るく、白飛びや輪郭の溶けが起きやすいが、"
        "露出を下げて画面全体を暗くするのは避けること．\n"
        "- 指定背景色を基準に「純白を避けたオフホワイト/ライトグレー（わずかに色味のある淡色）」を用い、"
        "背景だけが“眩しくならない”トーンに整えて靴の輪郭を確保すること．\n"
        "- ハイライトは硬く尖らせず、柔らかい光で白飛び感を抑えること．\n"
    ),
)


SAT_CONTRAST_FEATURE = "彩度コントラスト(背景-靴)"

_set_range(
    SAT_CONTRAST_FEATURE,
    -999.0,
    3.0,
    (
        "- 背景と靴の彩度差が小さく、靴が背景に埋もれて見えるため、"
        "背景の彩度を調整して、靴が自然に浮き立つコントラストをつくること．\n"
    ),
)

_set_range(
    SAT_CONTRAST_FEATURE,
    15.0,
    999.0,
    (
        "- 背景の彩度が靴よりも強くなり過ぎており、視線が背景に流れてしまうため、"
        "背景の彩度を下げるか低彩度の色に調整し、靴の色が主役として自然に目に入るようにすること．\n"
    ),
)

H_POS_FEATURE = "水平方向の位置"

_set_range(
    H_POS_FEATURE,
    0.0,
    0.25,
    (
        "- 靴の位置が画面左側に寄り過ぎており、視線の終着点として弱く埋もれた印象になるため、"
        "靴の中心が画像中央よりやや右側（全体幅の55%前後）に来るように配置して撮影すること．\n"
    ),
)

_set_range(
    H_POS_FEATURE,
    0.25,
    0.50,
    (
        "- 靴の位置がやや左寄りのため、"
        "靴の中心が画像中央より少し右側に来るように配置を調整し、視線の流れの終点として印象に残る構図にすること．\n"
    ),
)

_set_range(
    H_POS_FEATURE,
    0.75,
    1.01,
    (
        "- 靴の位置が右側に寄り過ぎて窮屈な印象になっているため、"
        "靴の中心が画像中央より少し右側（55%前後）に来るように、左側へわずかに寄せて余白を確保すること．\n"
    ),
)

VERT_POS_FEATURE = "垂直方向の位置"

_set_range(
    VERT_POS_FEATURE,
    0.0,
    0.20,
    (
        "- 靴の位置が画面上部に寄り過ぎており、余白とのバランスが不自然なため、"
        "靴の中心が画面の縦方向の中央よりやや上あたりに来るよう少し下方向へ配置を調整すること．\n"
    ),
)

_set_range(
    VERT_POS_FEATURE,
    0.50,
    0.80,
    (
        "- 靴の位置がやや下寄りで重たく見えるため、"
        "靴の中心が画面の縦方向の中央より少し上に来るように、構図を上方向へ調整すること．\n"
    ),
)

_set_range(
    VERT_POS_FEATURE,
    0.80,
    1.01,
    (
        "- 靴が画面の下部に寄り過ぎて圧迫感があり、視線が下に落ちてしまうため、"
        "靴の中心が縦方向の中央よりやや上になるよう大きく上方向へ配置を変更すること．\n"
    ),
)

CENTER_DIST_FEATURE = "中心からの距離"

_set_range(
    CENTER_DIST_FEATURE,
    0.25,
    0.5,
    (
        "- 靴の位置が画面中央からやや外れており印象が弱いため、"
        "2足の靴が画面の中央付近に自然に収まるように配置を調整し、視線を集めやすくすること．\n"
    ),
)

_set_range(
    CENTER_DIST_FEATURE,
    0.5,
    1.01,
    (
        "- 靴が画面の端側に寄り過ぎており視線が分散してしまうため、"
        "2足の靴が画面の中央近くにまとまるように配置し、主役として認識されやすい構図にすること．\n"
    ),
)

SHOEBOX_FEATURE = "靴の箱の有無"

PROMPT_RULES.setdefault(SHOEBOX_FEATURE, {})
PROMPT_RULES[SHOEBOX_FEATURE].setdefault(0, "")
PROMPT_RULES[SHOEBOX_FEATURE].setdefault(1, "")

_set(
    SHOEBOX_FEATURE,
    0,
    (
        "- 正規品であることや付属品の有無を伝えるため、"
        "状態の良い靴箱がある場合は、靴の後方や横に箱を控えめに配置して写し、"
        "靴が主役であることを保ちつつ安心感を与える構図にすること．\n"
    ),
)

_set(
    SHOEBOX_FEATURE,
    1,
    (
        "- 靴箱の存在感が強く、視線が分散して靴の魅力が伝わりにくいため、"
        "靴箱をフレーム外に出すか画面端に小さく配置し、"
        "2足の靴そのものが中央付近で主役として見える構図にすること．\n"
    ),
)

# =====================================================================
# 共通：売れにくい特徴リストからプロンプト生成
# =====================================================================

def build_prompt_from_bad_items(
    bad_items: List[Dict[str, Any]],
    top_k: int | None = None,
    shoes_top1: str | None = None,
) -> str:
    if not bad_items:
        return ""

    prompts: List[str] = []
    seen: set[str] = set()
    items = bad_items if top_k is None else bad_items[:top_k]

    print(f"DEBUG: Processing {len(items)} bad items")  # 追加

    for i,item in enumerate(items):
        fname = item.get("name")
        raw_v = item.get("value", 0)
        print(f"DEBUG: Item {i+1}: fname={fname}, value={raw_v}")  # 追加

        if not fname:
            continue

        try:
            v_bin = int(round(float(raw_v)))
        except Exception:
            v_bin = 0

        # ---------- 1) 類似色フラグ ----------
        if fname == SIMILAR_COLOR_FLAG and shoes_top1:
            similar_list = SIMILAR_COLOR_MAP.get(shoes_top1, [])
            text = ""

            if v_bin == 0 and similar_list:
                colors = "、".join(similar_list)
                text = (
                    f"- 靴の代表色が{shoes_top1}であるため、背景や小物に{colors}などの類似色を"
                    f"さりげなく取り入れて全体の統一感を出しつつ、靴を魅力的に見せること．\n"
                )
            elif v_bin == 1 and similar_list:
                comp_list = COMPLEMENT_COLOR_MAP.get(shoes_top1, [])
                if comp_list:
                    comp_colors = "・".join(comp_list)
                    text = (
                        f"- 靴と背景が類似色でまとまりすぎて靴が埋もれているため、類似色を減らし、"
                        f"白やグレーなどの無彩色や補色である{comp_colors}を背景に用いて"
                        f"靴を主役として際立たせること．\n"
                    )
                else:
                    text = (
                        "- 靴と背景の色味が近く靴の輪郭が目立ちにくいため、"
                        "類似色を控えめにし、白やグレーなど無彩色の背景で靴を際立たせること．\n"
                    )

            if text and text not in seen:
                prompts.append(text)
                seen.add(text)
            continue

        # ---------- 2) 補色フラグ ----------
        if fname == COMPLEMENT_COLOR_FLAG and shoes_top1:
            comp_list = COMPLEMENT_COLOR_MAP.get(shoes_top1, [])
            text = ""

            if v_bin == 0 and comp_list:
                colors = "・".join(comp_list)
                text = (
                    f"- 靴の代表色が{shoes_top1}であるため、背景や小物に補色である{colors}を"
                    f"ワンポイントで取り入れ、画面にメリハリを出しつつ靴を引き立てること．\n"
                )
            elif v_bin == 1 and comp_list:
                text = (
                    "- 補色のコントラストが強く視線が分散しているため、"
                    "補色の面積や彩度を抑え、靴が自然に主役として目に入るように調整すること．\n"
                )

            if text and text not in seen:
                prompts.append(text)
                seen.add(text)
            continue

        # ---------- 3) 背景色温度フラグ（動的処理） ----------
        if fname in (BG_TEMP_WARM_FEATURE, BG_TEMP_MID_FEATURE, BG_TEMP_COOL_FEATURE):
            text = _build_bg_temp_prompt(fname, v_bin, shoes_top1)
            if text and text not in seen:
                prompts.append(text)
                seen.add(text)
            continue

        # ---------- 4) 通常の 0/1 ルール ----------
        used = False
        rule_for_feature = PROMPT_RULES.get(fname)
        if rule_for_feature is not None:
            text = rule_for_feature.get(v_bin, "")
            if text and text not in seen:
                prompts.append(text)
                seen.add(text)
                used = True

        # ---------- 5) 連続値レンジルール ----------
        if (not used) and (fname in RANGE_RULES):
            try:
                v = float(raw_v)
            except Exception:
                v = None

            if v is not None:
                for (min_v, max_v, text) in RANGE_RULES[fname]:
                    if min_v <= v < max_v and text and text not in seen:
                        prompts.append(text)
                        seen.add(text)
                        break

    return " ".join(prompts)
