from __future__ import annotations

import base64
import io
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps


def get_base64_image(path: str) -> str | None:
    try:
        return base64.b64encode(Path(path).read_bytes()).decode()
    except FileNotFoundError:
        return None


def make_square_centered(
    img: Image.Image,
    size: int = 480,
    fill_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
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


def _pil_to_data_uri(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/{fmt.lower()};base64,{b64}"


def render_square_image_card(img: Image.Image, caption: str = "", size_px: int = 480) -> None:
    img_sq = make_square_centered(img, size=size_px)
    uri = _pil_to_data_uri(img_sq, fmt="PNG")
    st.markdown(
        f"""
        <div class="img-card" style="--img-size:{size_px}px">
            <img src="{uri}" alt="{caption}">
            {f'<div class="img-cap">{caption}</div>' if caption else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_square_image_card_from_path(path: Path, caption: str = "", size_px: int = 480) -> None:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    render_square_image_card(img, caption=caption, size_px=size_px)
