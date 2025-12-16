from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

WEB_CAM_RESOLUTION: Tuple[int, int] = (640, 480)
REFRESH_INTERVAL: float = 1.2
MAX_HISTORY_SECONDS: int = 20
SENSITIVITY_MIN: float = 0.3
SENSITIVITY_MAX: float = 0.8
SMOOTHING_ALPHA: float = 0.45
MIN_PLAY_SECONDS_DEFAULT: float = 20.0
MUSIC_PREVIEW_SECONDS: int = 30
CAPTION_MODEL_ID = "Salesforce/blip-image-captioning-base"
MAX_MUSIC_TOKENS: int = 1500
SEED_MAX: int = 2147483647
PLAYLIST_PATH = Path(__file__).with_name("playlist.py")
GROQ_MODEL_WRITER = "openai/gpt-oss-120b"
GROQ_MODEL_REVIEWER = "openai/gpt-oss-120b"
DEFAULT_MODE = "single"
MUSIC_MODEL_PRESETS: Dict[str, Dict[str, str]] = {
    "MusicGen Small (1.5B)": {
        "model_id": "facebook/musicgen-small",
        "summary": "最快速、記憶體需求最低，適合一般用途",
    },
    "MusicGen Medium (3.3B)": {
        "model_id": "facebook/musicgen-medium",
        "summary": "較大參數量，能生成更豐富層次但較吃記憶體",
    },
}
DEFAULT_MUSIC_MODEL_CHOICE = "MusicGen Small (1.5B)"
LLM_PRESETS: Dict[str, Dict[str, str]] = {
    "Gemini 3 Pro Preview": {
        "provider": "gemini",
        "writer_model": "gemini-3-pro-preview",
        "reviewer_model": "gemini-3-pro-preview",
    },
    "Gemini 2.5 Pro": {
        "provider": "gemini",
        "writer_model": "gemini-2.5-pro",
        "reviewer_model": "gemini-2.5-pro",
    },
    "Gemini 2.5 Flash": {
        "provider": "gemini",
        "writer_model": "gemini-2.5-flash",
        "reviewer_model": "gemini-2.5-flash",
    },
    "Gemini 2.5 Flash Preview": {
        "provider": "gemini",
        "writer_model": "gemini-2.5-flash-preview-09-2025",
        "reviewer_model": "gemini-2.5-flash-preview-09-2025",
    },
    "Gemini 2.5 Flash-Lite": {
        "provider": "gemini",
        "writer_model": "gemini-2.5-flash-lite",
        "reviewer_model": "gemini-2.5-flash-lite",
    },
    "Gemini 2.5 Flash-Lite Preview": {
        "provider": "gemini",
        "writer_model": "gemini-2.5-flash-lite-preview-09-2025",
        "reviewer_model": "gemini-2.5-flash-lite-preview-09-2025",
    },
    "Groq · GPT-OSS-120B": {
        "provider": "groq",
        "writer_model": GROQ_MODEL_WRITER,
        "reviewer_model": GROQ_MODEL_REVIEWER,
    },
    "Groq · Llama 3.1 8B": {
        "provider": "groq",
        "writer_model": "llama-3.1-8b-instant",
        "reviewer_model": "llama-3.1-8b-instant",
    },
}
DEFAULT_LLM_CHOICE = "Gemini 2.5 Flash"
EMOTION_DISPLAY_NAMES: Dict[str, str] = {
    "angry": "憤怒",
    "fear": "恐懼",
    "happy": "快樂",
    "sad": "悲傷",
    "surprise": "驚訝",
    "neutral": "平靜",
}
