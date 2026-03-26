# angle_features.py（__all__ を置かない）
import re
from pathlib import Path
from typing import Optional, Tuple, List
import pandas as pd

h_labels: List[str] = ["m135", "m90", "m45", "0", "45", "90", "135", "180"]
v_labels: List[str] = ["0", "45", "90"]

all_columns: List[str] = (
    [f"水平角度_{h}" for h in h_labels]
    + [f"垂直角度_{v}" for v in v_labels]
    + ["角度_その他"]
)

angle_label_pattern = re.compile(r"^(?P<h>m?\d+)_(?P<v>m?\d+)$")

def parse_angle_label_to_hv(label: str) -> Tuple[Optional[str], Optional[str], bool]:
    s = str(label).strip()
    m = angle_label_pattern.match(s)
    if not m:
        return None, None, False
    h = m.group("h"); v = m.group("v")
    ok = (h in h_labels) and (v in v_labels)
    return h, v, ok

def angle_onehot_fixed12(label: str) -> pd.DataFrame:
    row = dict.fromkeys(all_columns, 0)
    h, v, ok = parse_angle_label_to_hv(label)
    if ok:
        row[f"水平角度_{h}"] = 1
        row[f"垂直角度_{v}"] = 1
    else:
        row["角度_その他"] = 1
    return pd.DataFrame([row])

def angle_features_from_image_fixed12(img_path: str | Path, angle_model, class_labels: list[str], predict_fn=None) -> pd.DataFrame:
    try:
        p = str(Path(img_path))
        pred = predict_fn(Path(img_path), angle_model, class_labels) if predict_fn else angle_model.predict_image(Path(img_path), class_labels)  # type: ignore[attr-defined]
        return angle_onehot_fixed12(str(pred))
    except Exception:
        return angle_onehot_fixed12("INVALID")
