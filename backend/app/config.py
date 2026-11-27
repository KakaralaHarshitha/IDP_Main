"""Centralised configuration loaded from environment variables.

Every configurable value lives here so the rest of the application
imports ``config.<NAME>`` instead of reading ``os.environ`` directly.
A ``.env`` file in the backend root is loaded automatically when
python-dotenv is installed; otherwise the system environment is used.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    _env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(_env_path, override=False)
except ImportError:
    pass

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("IDP_DATA_DIR", str(BASE_DIR / "data")))
UPLOAD_DIR = Path(os.environ.get("IDP_UPLOAD_DIR", str(BASE_DIR / "uploads")))
DATABASE_PATH = Path(
    os.environ.get("IDP_DATABASE_PATH", str(DATA_DIR / "documents.db"))
)

# ── EasyOCR configuration ────────────────────────────────────────────
EASYOCR_LANGUAGES = [
    lang.strip()
    for lang in os.environ.get("IDP_EASYOCR_LANGUAGES", "en").split(",")
    if lang.strip()
]
EASYOCR_GPU = os.environ.get("IDP_EASYOCR_GPU", "0") == "1"
EASYOCR_MODEL_DIR = os.environ.get("IDP_EASYOCR_MODEL_DIR", "").strip() or None

# ── Confidence / Coverage thresholds ─────────────────────────────────
CONFIDENCE_HIGH = float(os.environ.get("IDP_CONFIDENCE_HIGH", "0.80"))
CONFIDENCE_MEDIUM = float(os.environ.get("IDP_CONFIDENCE_MEDIUM", "0.50"))

# ── Upload limits ────────────────────────────────────────────────────
MAX_UPLOAD_MB = int(os.environ.get("IDP_MAX_UPLOAD_MB", "20"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pdf"}
CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".pdf": "application/pdf",
}

# ── Server ───────────────────────────────────────────────────────────
HOST = os.environ.get("IDP_HOST", "127.0.0.1")
PORT = int(os.environ.get("IDP_PORT", "8000"))
LOG_LEVEL = os.environ.get("IDP_LOG_LEVEL", "INFO").upper()
