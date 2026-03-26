from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
CSV_DIR = DATA_DIR / "csv"
ASSETS_DIR = DATA_DIR / "assets"
DETECT_DIR = PROJECT_ROOT / "detect"
DEMO_IMAGES_DIR = PROJECT_ROOT / "demo-images"
DEFAULT_SAVE_DIR = PROJECT_ROOT / "system-images"


def _env_path(name: str) -> Path | None:
    value = os.getenv(name)
    return Path(value).expanduser() if value else None


def _dedupe_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return tuple(unique)


DEFAULT_STUDENT_ID = os.getenv("DEFAULT_STUDENT_ID", "demo")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")

MERCARI_SAVE_DIR = _env_path("MERCARI_SAVE_DIR") or DEFAULT_SAVE_DIR
YOLO_WEIGHTS_PATH = _env_path("YOLO_WEIGHTS_PATH")
SAM_CHECKPOINT_PATH = _env_path("SAM_CHECKPOINT_PATH")
MERCARI_BG_CSV_PATH = _env_path("MERCARI_BG_CSV_PATH")
ANGLE_MODEL_PATH = _env_path("ANGLE_MODEL_PATH")
ANGLE_CLASSES_PATH = _env_path("ANGLE_CLASSES_PATH")
BOX_MODEL_PATH = _env_path("BOX_MODEL_PATH")
BOX_CLASSES_PATH = _env_path("BOX_CLASSES_PATH")

MODEL_SEARCH_DIRS = _dedupe_paths(
    Path(env_dir).expanduser()
    for env_dir in (
        os.getenv("MERCARI_MODEL_DIR"),
        os.getenv("MERCARI_DATA_DIR"),
        os.getenv("MERCARI_BASE_DIR"),
    )
    if env_dir
)

RESOURCE_SEARCH_DIRS = _dedupe_paths(
    (*MODEL_SEARCH_DIRS, MODELS_DIR, CSV_DIR, DATA_DIR, PROJECT_ROOT)
)


def resolve_existing_path(*candidates: str | Path | None) -> Path | None:
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate).expanduser()
        try:
            if path.exists():
                return path
        except OSError:
            continue
    return None


def resolve_resource_path(
    *names: str,
    env_path: str | Path | None = None,
    extra_candidates: Iterable[str | Path] = (),
) -> Path:
    resolved = resolve_existing_path(env_path, *extra_candidates)
    if resolved is not None:
        return resolved

    search_names = [Path(name).name for name in names if name]
    for base_dir in RESOURCE_SEARCH_DIRS:
        for name in search_names:
            candidate = base_dir / name
            try:
                if candidate.exists():
                    return candidate
            except OSError:
                continue

    if env_path is not None:
        return Path(env_path).expanduser()
    extra_candidates = tuple(extra_candidates)
    if extra_candidates:
        return Path(extra_candidates[0]).expanduser()
    if search_names:
        return MODELS_DIR / search_names[0]
    raise ValueError("resolve_resource_path requires at least one candidate name")
