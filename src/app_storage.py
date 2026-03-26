from __future__ import annotations

import os
import re
from pathlib import Path

from PIL import Image, ImageOps

_STUDENT_ID_ALLOWED = re.compile(r"[^0-9A-Za-z_\-]+")


def sanitize_student_id(s: str) -> str:
    s = (s or "").strip()
    s = _STUDENT_ID_ALLOWED.sub("_", s)
    s = s.strip("_")
    return s[:64]


def sanitize_brand_token(brand: str) -> str:
    b = (brand or "").strip().lower().replace(" ", "_")
    b = sanitize_student_id(b)
    return b if b else "other"


def init_student_dirs(base_save_dir: Path, student_id: str) -> dict[str, Path]:
    root = base_save_dir / student_id
    input_dir = root / "input_images"
    analysis_dir = root / "analysis_images"
    gen_dir = root / "generated_images"
    input_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)
    return {"root": root, "input": input_dir, "analysis": analysis_dir, "generated": gen_dir}


def ensure_storage_ready(st, base_save_dir: Path) -> None:
    if "student_id_confirmed" not in st.session_state:
        st.session_state["student_id_confirmed"] = False
    if "student_id" not in st.session_state:
        st.session_state["student_id"] = ""
    if "student_dirs" not in st.session_state:
        st.session_state["student_dirs"] = None

    if "upload_seq" not in st.session_state:
        st.session_state["upload_seq"] = 0
    if "gen_seq" not in st.session_state:
        st.session_state["gen_seq"] = 0
    if "current_upload_seq" not in st.session_state:
        st.session_state["current_upload_seq"] = None
    if "current_upload_basestem" not in st.session_state:
        st.session_state["current_upload_basestem"] = None

    if not st.session_state.get("student_id_confirmed", False):
        default_id = sanitize_student_id(os.getenv("DEFAULT_STUDENT_ID", "demo"))
        st.session_state["student_id"] = default_id
        st.session_state["student_dirs"] = init_student_dirs(base_save_dir, default_id)
        st.session_state["student_id_confirmed"] = True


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
