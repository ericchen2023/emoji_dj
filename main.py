from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import re
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import quote_plus, unquote, urlparse

import cv2
import gradio as gr
import matplotlib
import torch

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from groq import Groq
from PIL import Image
from dotenv import load_dotenv
from transformers import (
    AutoProcessor,
    BlipForConditionalGeneration,
    BlipProcessor,
    MusicgenForConditionalGeneration,
)
import google.generativeai as genai
try:
    from deepface import DeepFace  # type: ignore[import]
except Exception as exc:  # pragma: no cover
    DeepFace = None
    warnings.warn(
        f"DeepFace 無法載入，將僅使用 FER/CK+：{exc}",
        RuntimeWarning,
    )
try:  # fer>=25 移除了頂層匯出，需後備匯入
    from fer import FER  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    from fer.fer import FER

import playlist as playlist_module
from playlist import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_EMOTION,
    EMOTION_ORDER,
    EMOTION_PRESETS,
)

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
    # Gemini family (Google Generative AI)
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
    # Groq-hosted models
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


def _reload_playlist_data() -> None:
    global playlist_module, EMOTION_PRESETS, EMOTION_ORDER, CONFIDENCE_THRESHOLD, DEFAULT_EMOTION
    playlist_module = importlib.reload(playlist_module)
    EMOTION_PRESETS = playlist_module.EMOTION_PRESETS
    EMOTION_ORDER = playlist_module.EMOTION_ORDER
    CONFIDENCE_THRESHOLD = playlist_module.CONFIDENCE_THRESHOLD
    DEFAULT_EMOTION = playlist_module.DEFAULT_EMOTION


def _quote_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _extract_track_id_from_source(source: str) -> str:
    if not source:
        return ""
    normalized = source.replace("soundcloud:", "")
    match = re.search(r"(tracks|playlists)(?:[/:]|%3A|:)(\d+)", normalized)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    cleaned = normalized.replace("https://api.soundcloud.com/", "").strip().strip("/")
    return cleaned


def _normalize_user_track_id(value: str | None) -> str:
    return _extract_track_id_from_source((value or "").strip())


def _collect_playlist_state(module) -> Dict[str, Dict[str, Any]]:
    state: Dict[str, Dict[str, Any]] = {}
    for key, preset in module.EMOTION_PRESETS.items():
        tracks = [
            {
                "title": track.title,
                "track_id": _extract_track_id_from_source(track.embed_url),
            }
            for track in preset.tracks
        ]
        state[key] = {"label": preset.label, "color": preset.color, "tracks": tracks}
    return state


def _serialize_playlist_content(
    state: Dict[str, Dict[str, Any]],
    emotion_order: List[str],
    confidence_threshold: float,
    default_emotion: str,
) -> str:
    ordered_keys: List[str] = [emotion for emotion in emotion_order if emotion in state]
    for emotion in state:
        if emotion not in ordered_keys:
            ordered_keys.append(emotion)

    lines: List[str] = [
        '"""情緒與播放設定對照表。"""',
        "",
        "from __future__ import annotations",
        "",
        "from dataclasses import dataclass",
        "from typing import Dict, Tuple",
        "",
        "",
        "@dataclass(frozen=True)",
        "class TrackInfo:",
        "    title: str",
        "    embed_url: str",
        "",
        "",
        "@dataclass(frozen=True)",
        "class EmotionPreset:",
        '    """封裝每種情緒的視覺與播放需求。"""',
        "",
        "    label: str",
        "    tracks: Tuple[TrackInfo, ...]",
        "    color: str",
        "",
        "",
        f"CONFIDENCE_THRESHOLD: float = {confidence_threshold}",
        f"DEFAULT_EMOTION: str = {_quote_string(default_emotion)}",
        "EMOTION_ORDER = [",
    ]
    for emotion in ordered_keys:
        lines.append(f"    {_quote_string(emotion)},")
    lines.extend(
        [
            "]",
            "",
            "",
            "def _track(title: str, track_id: str) -> TrackInfo:",
            '    return TrackInfo(title=title, embed_url=f"https://api.soundcloud.com/{track_id}")',
            "",
            "",
            "EMOTION_PRESETS: Dict[str, EmotionPreset] = {",
        ]
    )
    for emotion in ordered_keys:
        preset = state[emotion]
        lines.append(f"    {_quote_string(emotion)}: EmotionPreset(")
        lines.append(f"        label={_quote_string(preset['label'])},")
        lines.append("        tracks=(")
        for track in preset["tracks"]:
            lines.append(
                f"            _track({_quote_string(track['title'])}, {_quote_string(track['track_id'])}),"
            )
        lines.append("        ),")
        lines.append(f"        color={_quote_string(preset['color'])},")
        lines.append("    ),")
        lines.append("")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def _save_playlist_state(state: Dict[str, Dict[str, Any]], module) -> None:
    content = _serialize_playlist_content(
        state,
        module.EMOTION_ORDER,
        module.CONFIDENCE_THRESHOLD,
        module.DEFAULT_EMOTION,
    )
    PLAYLIST_PATH.write_text(content, encoding="utf-8")


def _append_track_to_playlist_file(emotion_key: str, title: str, track_id: str) -> None:
    normalized_id = _normalize_user_track_id(track_id)
    if not normalized_id:
        raise ValueError("無法判斷 SoundCloud Track/Playlist ID。")
    title = title.strip()
    if not title:
        raise ValueError("曲目標題不得為空。")
    module = importlib.reload(playlist_module)
    state = _collect_playlist_state(module)
    if emotion_key not in state:
        raise ValueError("找不到指定的情緒分類。")
    tracks = state[emotion_key]["tracks"]
    if any(item["track_id"] == normalized_id for item in tracks):
        raise ValueError("該曲目已存在於清單中。")
    tracks.append({"title": title, "track_id": normalized_id})
    _save_playlist_state(state, module)
    _reload_playlist_data()


def _delete_track_from_playlist_file(emotion_key: str, track_id: str) -> None:
    normalized_id = _normalize_user_track_id(track_id)
    if not normalized_id:
        raise ValueError("請提供正確的 Track ID。")
    module = importlib.reload(playlist_module)
    state = _collect_playlist_state(module)
    if emotion_key not in state:
        raise ValueError("找不到指定的情緒分類。")
    tracks = state[emotion_key]["tracks"]
    filtered = [item for item in tracks if item["track_id"] != normalized_id]
    if len(filtered) == len(tracks):
        raise ValueError("該 Track ID 不在此情緒播放清單中。")
    state[emotion_key]["tracks"] = filtered
    _save_playlist_state(state, module)
    _reload_playlist_data()


def _get_playlist_view_data(emotion_choice: str | None) -> Tuple[List[List[Any]], str, List[str]]:
    _reload_playlist_data()
    state = _collect_playlist_state(playlist_module)
    key = emotion_choice or DEFAULT_EMOTION
    playlist = state.get(key)
    tracks = playlist.get("tracks", []) if playlist else []
    rows: List[List[Any]] = [
        [idx + 1, track["title"], track["track_id"]]
        for idx, track in enumerate(tracks)
    ]
    if tracks:
        lines = ["目前清單："]
        for idx, track in enumerate(tracks, start=1):
            lines.append(f"{idx}. **{track['title']}** · Track ID：{track['track_id']}")
        markdown = "\n".join(lines)
    else:
        markdown = "此情緒尚未設定播放清單。"
    track_choices = [track["track_id"] for track in tracks]
    return rows, markdown, track_choices


def _parse_soundcloud_embed(embed_html: str) -> Tuple[str, str]:
    if not embed_html or "soundcloud" not in embed_html.lower():
        raise ValueError("請貼上 SoundCloud embed 程式碼。")
    url_match = re.search(r"url=([^&\"]+)", embed_html)
    if not url_match:
        raise ValueError("找不到 SoundCloud 網址。")
    decoded_url = unquote(url_match.group(1))
    if decoded_url.startswith("//"):
        decoded_url = "https:" + decoded_url
    track_id = _extract_track_id_from_source(decoded_url)
    if not track_id:
        raise ValueError("無法解析 SoundCloud track/playlist ID。")
    titles = re.findall(r'title="([^"]+)"', embed_html)
    if len(titles) >= 2:
        title = f"{titles[0]} - {titles[1]}"
    elif titles:
        title = titles[0]
    else:
        title = "SoundCloud Track"
    return title, track_id


def _handle_embed_parse(embed_html: str) -> Tuple[str, str, str]:
    if not (embed_html or "").strip():
        raise gr.Error("請貼上 SoundCloud embed 程式碼。")
    try:
        title, track_id = _parse_soundcloud_embed(embed_html)
    except ValueError as exc:  # pragma: no cover - 使用者手動輸入
        raise gr.Error(str(exc)) from exc
    status = f"已解析：**{title}** （{track_id}）"
    return title, track_id, status


def _handle_embed_add(
    embed_html: str,
    title_input: str,
    track_id_input: str,
    emotion_choice: str,
    view_emotion: str | None,
) -> Tuple[str, str, str, List[List[Any]], str, Any]:
    if not emotion_choice:
        raise gr.Error("請選擇要加入的情緒分類。")
    title = (title_input or "").strip()
    normalized_id = _normalize_user_track_id(track_id_input)
    if (not title or not normalized_id) and not (embed_html or "").strip():
        raise gr.Error("請先貼上 embed 程式碼或輸入完整的曲目信息。")
    if not title or not normalized_id:
        try:
            parsed_title, parsed_id = _parse_soundcloud_embed(embed_html)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        title = title or parsed_title
        normalized_id = normalized_id or parsed_id
    try:
        _append_track_to_playlist_file(emotion_choice, title, normalized_id)
    except ValueError as exc:  # pragma: no cover - 防呆訊息
        raise gr.Error(str(exc)) from exc
    pretty_name = EMOTION_DISPLAY_NAMES.get(emotion_choice, emotion_choice)
    status = f"✅ 已將 **{title}** 加入 {pretty_name} 播放清單（{normalized_id}）。"
    rows, markdown, choices = _get_playlist_view_data(view_emotion or emotion_choice)
    dropdown_update = gr.update(choices=choices, value=None)
    return title, normalized_id, status, rows, markdown, dropdown_update


def _handle_playlist_view_refresh(emotion_choice: str | None) -> Tuple[List[List[Any]], str, Any]:
    rows, markdown, choices = _get_playlist_view_data(emotion_choice)
    dropdown_update = gr.update(choices=choices, value=None)
    return rows, markdown, dropdown_update


def _handle_playlist_delete(
    emotion_choice: str | None,
    track_id_choice: str | None,
) -> Tuple[str, List[List[Any]], str, Any]:
    if not emotion_choice:
        raise gr.Error("請先選擇情緒分類。")
    if not track_id_choice:
        raise gr.Error("請先選擇要刪除的 Track ID。")
    try:
        _delete_track_from_playlist_file(emotion_choice, track_id_choice)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    rows, markdown, choices = _get_playlist_view_data(emotion_choice)
    dropdown_update = gr.update(choices=choices, value=None)
    pretty_name = EMOTION_DISPLAY_NAMES.get(emotion_choice, emotion_choice)
    status = f"🗑️ 已從 {pretty_name} 清單移除 Track {track_id_choice}。"
    return status, rows, markdown, dropdown_update

CAPTION_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MUSIC_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_caption_processor: BlipProcessor | None = None
_caption_model: BlipForConditionalGeneration | None = None
_caption_lock = threading.Lock()
# 依據不同 MusicGen 模型快取處理器與權重，避免重複載入
_music_processors: Dict[str, AutoProcessor] = {}
_music_models: Dict[str, MusicgenForConditionalGeneration] = {}
_music_lock = threading.Lock()
_gemini_configured = False

WRITER_SYSTEM_PROMPT = """你是一位實驗派影音配樂作曲家，專長把強烈情緒轉成大膽的聲音敘事。請直接產出可給 MusicGen 的精煉提示，務必具體、帶強烈情緒意象、具對比與創意。遵循下列輸出格式與指令（用簡短片語，避免廢話）：
1) Summary：一句話情緒與畫面。
2) Tempo：BPM 範圍 + 拍號 + 身體感（心跳/呼吸節奏）。
3) Key/Mode：調性或調式，交代張力（陰鬱/光亮/詭譎）。
4) Main Motif：主旋律/主音色與演奏法，寫情緒表情詞（撕裂/呢喃/怒吼）。
5) Layers/Mix：鼓/貝斯/和聲/環境層質感（飽和/毛邊/乾淨），頻段重心，立體聲寬度與顆粒感。
6) Dynamics/Sections：build-up、drop、break、突發靜默或錯拍，說明情緒升溫/崩落時間點。
7) Space/FX：混響/延遲/聲像/失真，描繪空間情緒（狹窄壓迫 / 遼闊釋放）。
8) References：年代/流派或兩種混搭（例：90s trip-hop + modern cinematic），用來加深情緒色彩。
鼓勵不協和音、極簡 vs 厚牆對比、節奏錯位等手法，但必須服務主情緒。禁止空泛形容詞，只寫可被製作的細節與情緒化感官描述。"""

REVIEWER_SYSTEM_PROMPT = """你是一位毒舌的 A&R + 混音總監，風格與 Writer 完全不同，專責挑錯並拉高創意/情緒張力。請用條列檢視並提出可執行的修改（不要重寫全文）：
- 情緒與創意：是否有獨特鉤子？仍有陳腔濫調可刪掉嗎？
- 節奏/調性一致性：BPM/拍號/調式是否明確且合理？是否需律動反差或錯位？
- 配器與音色：主旋律是否突出？低頻與鼓組占比是否過重/不足？是否缺少對比（厚/薄、乾/濕、柔/刺）？
- 動態與段落：build/drop/break 是否明確？是否該插入短暫靜默或強烈過門來拉情緒？
- 混音走向：空間深度、飽和/失真、立體聲像與耳糖（fx/risers/feedback）還能怎麼推？
最後給 2~3 條「必改」指令，強調情緒強化與辨識度提升。避免空話，只給具體、可操作的改進。"""

try:
    _detector = FER(mtcnn=True)
except Exception:  # pragma: no cover - 若未安裝 mtcnn 則退回預設
    _detector = FER()

load_dotenv()

try:
    _ckplus_detector = FER(mtcnn=True, emotion_model="ck+")
except Exception:  # pragma: no cover - 若 ck+ 權重不可用則略過
    _ckplus_detector = None

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "Noto Sans CJK TC",
    "SimHei",
    "PMingLiU",
    "DejaVu Sans",
]


def _blank_frame() -> np.ndarray:
    height, width = WEB_CAM_RESOLUTION[1], WEB_CAM_RESOLUTION[0]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 20)
    return canvas


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return b, g, r


def _empty_distribution() -> Dict[str, float]:
    return {emotion: 0.0 for emotion in EMOTION_ORDER}


def _enhance_frame(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        return frame
    yuv = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(yuv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y = clahe.apply(y)
    merged = cv2.merge((y, cr, cb))
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB)


def _smooth_distribution(
    previous: Dict[str, float] | None, current: Dict[str, float], alpha: float = SMOOTHING_ALPHA
) -> Dict[str, float]:
    previous = previous or _empty_distribution()
    blended: Dict[str, float] = {}
    for emotion in EMOTION_ORDER:
        prev_val = previous.get(emotion, 0.0)
        cur_val = current.get(emotion, 0.0)
        blended[emotion] = alpha * cur_val + (1 - alpha) * prev_val
    total = sum(blended.values())
    if total > 0:
        blended = {emotion: value / total for emotion, value in blended.items()}
    return blended


def _normalize_distribution(emotions: Dict[str, float]) -> Dict[str, float]:
    normalized = {emotion: float(emotions.get(emotion, 0.0) or 0.0) for emotion in EMOTION_ORDER}
    total = sum(normalized.values())
    if total > 0:
        normalized = {emotion: value / total for emotion, value in normalized.items()}
    return normalized


def _average_distributions(distributions: List[Dict[str, float]]) -> Dict[str, float]:
    if not distributions:
        return _empty_distribution()
    fused = _empty_distribution()
    for dist in distributions:
        for emotion in EMOTION_ORDER:
            fused[emotion] += dist.get(emotion, 0.0)
    count = len(distributions)
    return {emotion: value / count for emotion, value in fused.items()}


def _ckplus_distribution(face_rgb: np.ndarray) -> Dict[str, float] | None:
    if _ckplus_detector is None or face_rgb.size == 0:
        return None
    try:
        detections = _ckplus_detector.detect_emotions(face_rgb)
    except Exception:
        return None
    if not detections:
        return None
    emotions = detections[0].get("emotions", {})
    return _normalize_distribution(emotions)


def _deepface_distribution(face_rgb: np.ndarray) -> Dict[str, float] | None:
    if DeepFace is None or face_rgb.size == 0:
        return None
    face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
    try:
        analysis = DeepFace.analyze(
            face_bgr,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="skip",
        )
    except Exception:
        return None
    if isinstance(analysis, list):
        analysis = analysis[0]
    emotions = analysis.get("emotion") or {}
    mapped: Dict[str, float] = {}
    for src, value in emotions.items():
        key = src.lower()
        target = None
        if key in {"happy"}:
            target = "happy"
        elif key in {"sad"}:
            target = "sad"
        elif key in {"angry", "mad"}:
            target = "angry"
        elif key in {"fear", "scared"}:
            target = "fear"
        elif key in {"surprise", "surprised"}:
            target = "surprise"
        elif key in {"neutral", "calm"}:
            target = "neutral"
        if target:
            mapped[target] = mapped.get(target, 0.0) + float(value)
    if not mapped:
        return None
    return _normalize_distribution(mapped)


def _ensemble_face_distribution(face_rgb: np.ndarray, base_distribution: Dict[str, float]) -> Dict[str, float]:
    distributions = [base_distribution]
    ck_dist = _ckplus_distribution(face_rgb)
    if ck_dist:
        distributions.append(ck_dist)
    deepface_dist = _deepface_distribution(face_rgb)
    if deepface_dist:
        distributions.append(deepface_dist)
    return _average_distributions(distributions)


def _apply_ensemble(detections: List[Dict], frame_rgb: np.ndarray) -> List[Dict[str, Any]]:
    if not detections:
        return []
    height, width = frame_rgb.shape[:2]
    fused_detections: List[Dict[str, Any]] = []
    for det in detections:
        box = det.get("box")
        if box is None:
            continue
        x, y, w, h = [int(value) for value in box]
        if w <= 0 or h <= 0:
            continue
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(width, x0 + w)
        y1 = min(height, y0 + h)
        face_rgb = frame_rgb[y0:y1, x0:x1]
        base_distribution = _normalize_distribution(det.get("emotions", {}))
        fused_distribution = _ensemble_face_distribution(face_rgb, base_distribution)
        fused_detections.append({"box": box, "emotions": fused_distribution})
    return fused_detections


def _require_env(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(f"缺少必要金鑰：請設定環境變數 {key}。")
    return value


def _get_llm_preset(choice: str | None) -> Dict[str, str]:
    if choice in LLM_PRESETS:
        return LLM_PRESETS[choice]
    return LLM_PRESETS[DEFAULT_LLM_CHOICE]


def _get_music_model_id(choice: str | None) -> str:
    if choice in MUSIC_MODEL_PRESETS:
        return MUSIC_MODEL_PRESETS[choice]["model_id"]
    return MUSIC_MODEL_PRESETS[DEFAULT_MUSIC_MODEL_CHOICE]["model_id"]


def _ensure_gemini_client() -> None:
    global _gemini_configured
    if _gemini_configured:
        return
    api_key = _require_env("GEMINI_API_KEY")
    genai.configure(api_key=api_key)
    _gemini_configured = True


def _gemini_chat(system_prompt: str, user_prompt: str, model: str) -> str:
    _ensure_gemini_client()
    model_client = genai.GenerativeModel(model, system_instruction=system_prompt)
    response = model_client.generate_content(user_prompt)
    text = ""
    try:
        raw_text = getattr(response, "text", None)
        text = (raw_text or "").strip()
    except (ValueError, AttributeError):
        text = ""
    if text:
        return text
    candidates = []
    for candidate in getattr(response, "candidates", []) or []:
        parts = getattr(candidate, "content", None)
        if not parts:
            continue
        for part in getattr(parts, "parts", []) or []:
            part_text = getattr(part, "text", None)
            if part_text:
                candidates.append(part_text)
    combined = "\n".join(fragment.strip() for fragment in candidates if fragment.strip())
    if not combined:
        finish_reason = None
        if hasattr(response, "candidates") and response.candidates:
            finish_reason = getattr(response.candidates[0], "finish_reason", None)
        prompt_feedback = getattr(response, "prompt_feedback", None)
        error_msg = "Gemini API 未回傳任何內容。"
        if finish_reason:
            error_msg += f" Finish reason: {finish_reason}."
        if prompt_feedback:
            error_msg += f" Prompt feedback: {prompt_feedback}."
        error_msg += " 請檢查內容政策或稍後再試。"
        raise RuntimeError(error_msg)
    return combined


def _pil_from_numpy(image: np.ndarray) -> Image.Image:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype("uint8")
    return Image.fromarray(image)


def _load_music_model(model_id: str) -> Tuple[AutoProcessor, MusicgenForConditionalGeneration]:
    global _music_processors, _music_models
    with _music_lock:
        cached_processor = _music_processors.get(model_id)
        cached_model = _music_models.get(model_id)
        if cached_processor is None or cached_model is None:
            processor = AutoProcessor.from_pretrained(model_id)
            model_kwargs = {}
            if torch.cuda.is_available():
                model_kwargs["torch_dtype"] = torch.float16
            loaded_model = MusicgenForConditionalGeneration.from_pretrained(
                model_id,
                **model_kwargs,
            )
            loaded_model.to(MUSIC_DEVICE)
            loaded_model.eval()
            _music_processors[model_id] = processor
            _music_models[model_id] = loaded_model
            cached_processor = processor
            cached_model = loaded_model
    assert cached_processor is not None and cached_model is not None
    return cached_processor, cached_model


def _load_caption_model() -> Tuple[BlipProcessor, BlipForConditionalGeneration]:
    global _caption_processor, _caption_model
    with _caption_lock:
        if _caption_processor is None or _caption_model is None:
            model_kwargs = {}
            if torch.cuda.is_available():
                model_kwargs["torch_dtype"] = torch.float16
            _caption_processor = BlipProcessor.from_pretrained(CAPTION_MODEL_ID)
            _caption_model = BlipForConditionalGeneration.from_pretrained(
                CAPTION_MODEL_ID,
                **model_kwargs,
            )
            _caption_model.to(CAPTION_DEVICE)
            _caption_model.eval()
    return _caption_processor, _caption_model


def _summarize_image_attributes(image: np.ndarray | None) -> str:
    if image is None or image.size == 0:
        return ""
    rgb = image.astype("uint8")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    brightness = float(np.mean(hsv[..., 2]))
    saturation = float(np.mean(hsv[..., 1]))
    descriptors: List[str] = []
    if brightness >= 185:
        descriptors.append("scene is bathed in intense light with crisp highlights")
    elif brightness <= 70:
        descriptors.append("scene sits in low light with heavy shadows")
    else:
        descriptors.append("lighting is balanced with moderate shadow depth")
    if saturation >= 140:
        descriptors.append("colors feel vivid and saturated")
    elif saturation <= 60:
        descriptors.append("palette appears muted and desaturated")
    rgb_means = np.mean(rgb.reshape(-1, 3), axis=0)
    dominant_idx = int(np.argmax(rgb_means))
    dominant_descriptions = [
        "warm reddish/orange tones",
        "lush green-mid tones",
        "cool blue highlights",
    ]
    descriptors.append(f"dominant color trend leans toward {dominant_descriptions[dominant_idx]}")
    contrast = float(np.std(rgb))
    if contrast >= 65:
        descriptors.append("overall contrast is high with sharp edges")
    elif contrast <= 35:
        descriptors.append("overall contrast is soft and hazy")
    return "; ".join(descriptors)


def _scene_components(caption: str, attributes: str) -> str:
    text = caption.strip()
    segments = re.split(r"[.;]", text)
    subject = next((s.strip() for s in segments if s.strip()), "")
    background = text[len(subject) :].strip(", .;") if subject else ""
    people_keywords = ["person", "people", "man", "woman", "kid", "child", "human", "crowd", "couple", "group"]
    people_tag = "偵測不到人物相關描述"
    lower_caption = text.lower()
    if any(word in lower_caption for word in people_keywords):
        people_tag = "包含人物或群眾"
    lighting = "" if not attributes else attributes.split(";")[0].strip()
    lines = []
    if subject:
        lines.append(f"- 主體：{subject}")
    if background:
        lines.append(f"- 背景/環境：{background}")
    if lighting:
        lines.append(f"- 光線：{lighting}")
    lines.append(f"- 人物：{people_tag}")
    return "\n".join(lines)


def _visual_style_tags(image: np.ndarray | None) -> str:
    if image is None or image.size == 0:
        return ""
    rgb = image.astype("uint8")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    brightness = float(np.mean(hsv[..., 2]))
    saturation = float(np.mean(hsv[..., 1]))
    contrast = float(np.std(rgb))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edge_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    rgb_means = np.mean(rgb.reshape(-1, 3), axis=0)
    dominant_idx = int(np.argmax(rgb_means))

    tags: List[str] = []
    tags.append("暖色調" if dominant_idx == 0 else ("冷色調" if dominant_idx == 2 else "中性色調"))
    if brightness >= 185:
        tags.append("高亮")
    elif brightness <= 70:
        tags.append("低光")
    else:
        tags.append("中性光")
    if saturation >= 140:
        tags.append("高飽和")
    elif saturation <= 60:
        tags.append("低飽和")
    else:
        tags.append("中等飽和")
    if contrast >= 65:
        tags.append("高對比")
    elif contrast <= 35:
        tags.append("柔和對比")
    else:
        tags.append("中等對比")
    if edge_var >= 300:
        tags.append("複雜背景")
    elif edge_var <= 80:
        tags.append("簡潔背景")
    else:
        tags.append("中等細節")
    return "、".join(tags)


def _guess_top_emotion(emotion_summary: str) -> str:
    summary_lower = emotion_summary.lower()
    for key in ["happy", "joy", "upbeat"]:
        if key in summary_lower:
            return "happy"
    for key in ["sad", "melanch"]:
        if key in summary_lower:
            return "sad"
    for key in ["angry", "tense"]:
        if key in summary_lower:
            return "angry"
    for key in ["fear", "suspense"]:
        if key in summary_lower:
            return "fear"
    for key in ["surprise", "playful"]:
        if key in summary_lower:
            return "surprise"
    return "neutral"


def _music_style_hint(emotion_summary: str, style_tags: str) -> str:
    emo = _guess_top_emotion(emotion_summary)
    mapping = {
        "happy": ("110-130 BPM", "明亮合成器、電吉他、動感鼓組"),
        "sad": ("60-80 BPM", "鋼琴、弦樂、柔和 Pad"),
        "angry": ("120-150 BPM", "重鼓組、失真吉他、工業噪音"),
        "fear": ("60-90 BPM", "低頻 Drone、環境聲、顫音弦樂"),
        "surprise": ("100-120 BPM", "節奏感 Pluck、電鋼琴、手拍/打擊"),
        "neutral": ("70-100 BPM", "LoFi 鼓、電鋼琴、輕微環境音"),
    }
    bpm, instruments = mapping.get(emo, ("90-110 BPM", "鼓組、合成器、貝斯"))
    style_note = f"風格標籤：{style_tags}" if style_tags else ""
    return f"建議節奏：{bpm}\n建議樂器：{instruments}" + (f"\n{style_note}" if style_note else "")


def _prompt_mix_breakdown(scene_description: str, emotion_summary: str, user_style: str | None) -> str:
    style_present = bool((user_style or "").strip())
    if style_present:
        weights = {"場景": 40, "情緒": 35, "自訂風格": 25}
    else:
        weights = {"場景": 50, "情緒": 50}
    rows = [f"- 場景 {weights['場景']}%：{scene_description[:120]}…"]
    rows.append(f"- 情緒 {weights['情緒']}%：{emotion_summary}")
    if style_present:
        rows.append(f"- 自訂風格 {weights['自訂風格']}%：{(user_style or '').strip()[:120]}…")
    return "\n".join(rows)


def _describe_scene_with_local_blip(image: np.ndarray) -> str:
    processor, model = _load_caption_model()
    pil_image = _pil_from_numpy(image)
    inputs = processor(images=pil_image, return_tensors="pt")
    inputs = {key: tensor.to(CAPTION_DEVICE) for key, tensor in inputs.items()}
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=96,
            num_beams=3,
            repetition_penalty=1.05,
        )
    caption = processor.decode(generated_ids[0], skip_special_tokens=True).strip()
    if not caption:
        raise RuntimeError("BLIP 模型未產生描述")
    attributes = _summarize_image_attributes(image)
    if attributes:
        return f"{caption}. {attributes}"
    return caption


def _describe_scene(image: np.ndarray) -> str:
    return _describe_scene_with_local_blip(image)


def _summarize_emotion_for_prompt(image: np.ndarray) -> str:
    enhanced = _enhance_frame(image.astype("uint8"))
    detections = _detector.detect_emotions(enhanced)
    ensemble_detections = _apply_ensemble(detections, enhanced)
    distribution, top_emotion, top_score = _aggregate_emotions(ensemble_detections, "single")
    if top_score <= 0:
        return "calm neutral atmosphere"
    descriptors = {
        "happy": "upbeat joyful energy",
        "sad": "melancholic slow tempo",
        "angry": "tense percussive drive",
        "fear": "ambient suspenseful texture",
        "surprise": "playful unpredictable groove",
        "neutral": "calm neutral atmosphere",
    }
    dominant = descriptors.get(top_emotion, "calm neutral atmosphere")
    extra = ", ".join(
        f"{EMOTION_DISPLAY_NAMES.get(emotion, emotion)} {value*100:.0f}%"
        for emotion, value in distribution.items()
        if value >= 0.15
    )
    return f"{dominant}; emotion breakdown: {extra or 'neutral focus'}"


def _groq_chat(system_prompt: str, user_prompt: str, model: str) -> str:
    api_key = _require_env("GROQ_API_KEY")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content.strip()


def _invoke_llm(choice: str | None, role: str, system_prompt: str, user_prompt: str) -> str:
    preset = _get_llm_preset(choice)
    model_key = "writer_model" if role == "writer" else "reviewer_model"
    model_name = preset.get(model_key)
    if not model_name:
        raise RuntimeError("未設定對應的 LLM 模型。")
    provider = preset.get("provider")
    try:
        if provider == "groq":
            return _groq_chat(system_prompt, user_prompt, model_name)
        if provider == "gemini":
            return _gemini_chat(system_prompt, user_prompt, model_name)
        raise RuntimeError(f"未知的 LLM 提供者：{provider}")
    except Exception as exc:  # pragma: no cover - 外部 API 可能異常
        message = str(exc).lower()
        if "429" in message or "rate limit" in message:
            raise gr.Error("LLM API 已達流量限制，請稍後再試或切換其他模型。") from exc
        raise


def _run_reflection_prompt(prompt: str, llm_choice: str | None) -> Tuple[str, str, str]:
    first = _invoke_llm(llm_choice, "writer", WRITER_SYSTEM_PROMPT, prompt)
    feedback = _invoke_llm(llm_choice, "reviewer", REVIEWER_SYSTEM_PROMPT, first)
    refinement_request = (
        "以下是我寫的音樂描述：\n"
        f"{first}\n\n這是製作人的建議：\n{feedback}\n\n"
        "請嚴格依照系統格式重寫：保持 Summary/Tempo/Key/Main Motif/Layers/Mix/Dynamics/Space/References 的段落，語氣更命令式，減少贅字，強調可製作的動作指令、頻段與動態，讓主情緒更強烈且可操作。"
    )
    second = _invoke_llm(llm_choice, "writer", WRITER_SYSTEM_PROMPT, refinement_request)
    return first, feedback, second


def _generate_music_clip(
    prompt: str,
    music_model_choice: str | None,
    seed: int | None = None,
    duration: int = MUSIC_PREVIEW_SECONDS,
) -> Tuple[int, np.ndarray]:
    model_id = _get_music_model_id(music_model_choice)
    processor, model = _load_music_model(model_id)
    inputs = processor(
        text=[prompt],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    tensor_inputs = {
        key: value.to(MUSIC_DEVICE) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    frame_rate = getattr(model.config.audio_encoder, "frame_rate", 50)
    max_length = getattr(model.generation_config, "max_length", MAX_MUSIC_TOKENS)
    requested_tokens = max(int(frame_rate * duration), frame_rate * 4)
    max_new_tokens = min(requested_tokens, MAX_MUSIC_TOKENS, max_length or MAX_MUSIC_TOKENS)
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        audio_values = model.generate(
            **tensor_inputs,
            do_sample=True,
            guidance_scale=3.0,
            max_new_tokens=max_new_tokens,
        )
    sampling_rate = getattr(model.config.audio_encoder, "sampling_rate", 32000)
    audio = audio_values[0].detach().cpu().numpy()
    audio_waveform = np.squeeze(audio).astype(np.float32)
    audio_waveform = np.clip(audio_waveform, -1.0, 1.0)
    return sampling_rate, audio_waveform


def _compose_direct_prompt(
    emotion_summary: str,
    scene_description: str,
    style_text: str,
    emo_boost: str,
) -> str:
    lines = [
        "[Direct Music Prompt · 無 LLM 模式]",
        f"情緒摘要：{emotion_summary}",
        f"場景描述：{scene_description}",
    ]
    if style_text:
        lines.append(f"自訂風格：{style_text}")
    if emo_boost:
        lines.append(f"情緒強化提示：{emo_boost}")
    lines.append(
        "請依上述資訊設定節奏、調性、主要樂器、配器層次與混音空間，讓音樂忠實呈現場景與情緒。"
    )
    return "\n".join(lines)


def _prepare_music_prompt(
    image: np.ndarray,
    llm_choice: str | None,
    user_style: str | None,
    use_reflection: bool,
    reflection_lock: bool,
    cached_reflection: Dict[str, str] | None,
) -> Tuple[str, str, str, str, str, str, str, str, str, Dict[str, str] | None]:
    scene_description = _describe_scene(image)
    emotion_summary = _summarize_emotion_for_prompt(image)
    attributes = _summarize_image_attributes(image)
    scene_details = _scene_components(scene_description, attributes)
    style_tags = _visual_style_tags(image)
    intensity_hints = {
        "angry": "提升攻擊性：重擊鼓、失真吉他/貝斯、飽和壓縮、尖銳噴濺的高頻，瞬態可以刻意剪切；加入工業噪音或機械節奏錯位。",
        "fear": "營造壓迫：低頻隆隆、顫動弦樂、顆粒環境音、呼吸/心跳聲；使用不協和度、持續張力與突發靜默。",
        "surprise": "放大反差：突然的銅管/合成器銳刺、切分與停頓、錯拍落點、突入的高頻 FX；用突襲式 build-drop。",
        "happy": "保持明亮推進：清晰節奏鈴聲、彈跳貝斯、立體聲寬度與活潑打擊。",
        "sad": "強化陰鬱：稀疏節奏、空氣感鋼琴/弦樂、緩慢顫音、暗色和聲，保留呼吸空間。",
        "neutral": "維持平衡：中性鼓組、溫和 pad、簡潔和聲，避免過度渲染但保留細節。",
    }
    top_emo = _guess_top_emotion(emotion_summary)
    emo_boost = intensity_hints.get(top_emo, "")
    base_prompt = (
        "請根據以下資訊描述一段可供音樂生成模型使用的提示：\n"
        f"情緒：{emotion_summary}\n"
        f"場景：{scene_description}\n"
        "請融合兩者並描述節奏、調性、主要樂器、氛圍及任何環境音，且音樂需強烈、戲劇化地展現主情緒。"
        + (f"\n情緒強化指令：{emo_boost}" if emo_boost else "")
    )
    style_text = (user_style or "").strip()
    if style_text:
        base_prompt += (
            "\n使用者指定風格："
            f"{style_text}\n請務必保留該風格特徵（例如樂器、年代、混音手法）並與主情緒協調。"
        )
    draft: str
    feedback: str
    refined: str
    reflection_record: Dict[str, str] | None = None
    if use_reflection:
        if reflection_lock and cached_reflection:
            draft = cached_reflection.get("draft", "")
            feedback = cached_reflection.get("feedback", "")
            refined = cached_reflection.get("refined", "")
            reflection_record = cached_reflection
        else:
            draft, feedback, refined = _run_reflection_prompt(base_prompt, llm_choice)
            reflection_record = {"draft": draft, "feedback": feedback, "refined": refined}
    else:
        refined = _compose_direct_prompt(emotion_summary, scene_description, style_text, emo_boost)
        draft = "Reflection 已停用，直接使用情緒 + 場景 + 自訂風格產生指示。"
        feedback = "Reflection 已停用。"
        reflection_record = None
    prompt_mix = _prompt_mix_breakdown(scene_description, emotion_summary, style_text)
    music_hint = _music_style_hint(emotion_summary, style_tags)
    return (
        emotion_summary,
        scene_description,
        draft,
        feedback,
        refined,
        scene_details,
        style_tags,
        prompt_mix,
        music_hint,
        reflection_record,
    )


def _generate_music_session(
    image: np.ndarray | None,
    llm_choice: str | None,
    music_model_choice: str | None,
    user_style: str | None,
    seed: int | None,
    seed_lock: bool | None,
    use_reflection: bool | None,
    reflection_lock: bool | None,
    reflection_cache: Dict[str, str] | None,
):
    if image is None:
        raise gr.Error("請先上傳或拍攝一張圖片。")
    try:
        active_choice = llm_choice or DEFAULT_LLM_CHOICE
        use_reflection_flag = bool(use_reflection)
        reflection_lock_flag = bool(reflection_lock) if use_reflection_flag else False
        cached_reflection = reflection_cache if isinstance(reflection_cache, dict) else None
        (
            emotion_summary,
            scene_description,
            draft,
            feedback,
            refined,
            scene_details,
            style_tags,
            prompt_mix,
            music_hint,
            reflection_record,
        ) = _prepare_music_prompt(
            image,
            active_choice,
            user_style,
            use_reflection_flag,
            reflection_lock_flag,
            cached_reflection,
        )
        if seed_lock:
            effective_seed = seed if seed is not None else random.randint(0, SEED_MAX)
        else:
            effective_seed = random.randint(0, SEED_MAX)
        sampling_rate, audio_waveform = _generate_music_clip(
            refined, music_model_choice, effective_seed
        )
        audio_player = (sampling_rate, audio_waveform)
        seed_info = f"Seed: {effective_seed}"
        status = (
            "已根據圖片背景與情緒產生專屬音樂。"
            f" （MusicGen 模型：{music_model_choice or DEFAULT_MUSIC_MODEL_CHOICE}，{seed_info}）"
            " 若需再次嘗試，可重新上傳圖片或調整畫面。"
        )
        return (
            emotion_summary,
            scene_description,
            draft,
            feedback,
            refined,
            scene_details,
            style_tags,
            prompt_mix,
            music_hint,
            audio_player,
            status,
            effective_seed,
            reflection_record if use_reflection_flag else None,
        )
    except Exception as exc:  # pragma: no cover - 外部服務錯誤
        raise gr.Error(f"生成音樂時發生問題：{exc}") from exc


def _annotate_frame(
    frame: np.ndarray | None,
    emotion: str,
    confidence: float,
    face_summaries: List[Dict[str, Any]] | None = None,
) -> np.ndarray:
    if frame is None:
        frame = _blank_frame()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    overlay = bgr_frame.copy()
    color = _hex_to_bgr(EMOTION_PRESETS[emotion].color)
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], overlay.shape[0]), color, thickness=-1)
    alpha = 0.18
    cv2.addWeighted(overlay, alpha, bgr_frame, 1 - alpha, 0, bgr_frame)
    label_text = f"{emotion.upper()} {confidence*100:04.1f}%"
    cv2.putText(
        bgr_frame,
        label_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if face_summaries:
        for idx, summary in enumerate(face_summaries, start=1):
            box = summary.get("box")
            if not box:
                continue
            x, y, w, h = [int(value) for value in box]
            box_color = _hex_to_bgr(
                EMOTION_PRESETS.get(summary["emotion"], EMOTION_PRESETS[DEFAULT_EMOTION]).color
            )
            cv2.rectangle(bgr_frame, (x, y), (x + w, y + h), box_color, 2)
            face_label = f"{idx}:{summary['emotion'].upper()} {summary['score']*100:04.1f}%"
            cv2.putText(
                bgr_frame,
                face_label,
                (x, max(y - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)


def _build_pie_chart(distribution: Dict[str, float]) -> go.Figure:
    values = [distribution.get(emotion, 0.0) for emotion in EMOTION_ORDER]
    if sum(values) == 0:
        values = [1 for _ in EMOTION_ORDER]
    colors = [EMOTION_PRESETS[emotion].color for emotion in EMOTION_ORDER]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=[EMOTION_DISPLAY_NAMES.get(e, e) for e in EMOTION_ORDER],
                values=values,
                marker=dict(colors=colors, line=dict(color="#ffffff", width=1)),
                hole=0.45,
            )
        ]
    )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), title="當前情緒分佈")
    return fig


def _build_line_chart(history: List[Dict[str, float]]):
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.set_title("過去 20 秒主要情緒信心")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, MAX_HISTORY_SECONDS)
    ax.set_xlabel("時間 (秒)")
    ax.set_ylabel("信心")
    ax.grid(True, linestyle="--", alpha=0.3)
    if history:
        base_time = max(history[-1]["ts"] - MAX_HISTORY_SECONDS, history[0]["ts"])
        xs = [min(item["ts"] - base_time, MAX_HISTORY_SECONDS) for item in history]
        ys = [item["score"] for item in history]
        colors = [EMOTION_PRESETS[item["emotion"]].color for item in history]
        ax.plot(xs, ys, color="#264653", linewidth=1.5)
        ax.scatter(xs, ys, c=colors, s=45, zorder=3)
        for x_val, y_val, item in zip(xs, ys, history):
            ax.text(
                x_val,
                min(y_val + 0.04, 1.02),
                EMOTION_DISPLAY_NAMES.get(item["emotion"], item["emotion"]),
                fontsize=8,
                ha="center",
                color="#1d3557",
            )
    fig.tight_layout()
    return fig


def _build_emotion_card(emotion: str, confidence: float) -> str:
    preset = EMOTION_PRESETS[emotion]
    display_name = EMOTION_DISPLAY_NAMES.get(emotion, emotion)
    return f"""
    <div style="padding:24px;background:{preset.color};color:#0b1525;text-align:center;font-weight:700;font-size:2.4rem;border-radius:12px;">
        <div>{display_name}</div>
        <div style="font-size:1.2rem;margin-top:4px;">信心 {confidence*100:.1f}% · {preset.label}</div>
    </div>
    """


def _select_track(
    emotion: str,
    track_state: Dict[str, Any] | None,
    min_play_seconds: float,
    now: float,
) -> Tuple[Dict[str, Any], bool, float]:
    track_state = track_state or {}
    current_emotion = track_state.get("emotion")
    track_url = track_state.get("track_url")
    locked_until = float(track_state.get("locked_until", 0.0) or 0.0)
    if current_emotion == emotion and track_url:
        return track_state, False, 0.0
    if track_url and locked_until and now < locked_until:
        return track_state, False, locked_until - now
    preset = EMOTION_PRESETS[emotion]
    track = random.choice(preset.tracks)
    updated = {
        "emotion": emotion,
        "track_url": track.embed_url,
        "track_title": track.title,
        "last_changed": now,
        "locked_until": now + max(min_play_seconds, 0.0),
    }
    return updated, True, 0.0


def _build_soundcloud_embed(emotion: str, track_state: Dict[str, str]) -> str:
    preset = EMOTION_PRESETS[emotion]
    encoded_url = quote_plus(track_state.get("track_url", preset.tracks[0].embed_url))
    title = track_state.get("track_title", preset.tracks[0].title)
    color = preset.color.lstrip("#") or "ff5500"
    return f"""
    <iframe width="100%" height="320" scrolling="no" frameborder="no" allow="autoplay"
        src="https://w.soundcloud.com/player/?url={encoded_url}&color=%23{color}&auto_play=true&hide_related=true&show_comments=false&show_user=false&show_reposts=false&show_teaser=false&visual=true">
    </iframe>
    <div style="font-size:0.9rem;text-align:center;margin-top:4px;">來源：SoundCloud · {title}</div>
    """


def _aggregate_emotions(detections: List[Dict], mode: str) -> Tuple[Dict[str, float], str, float]:
    distribution = _empty_distribution()
    if not detections:
        return distribution, DEFAULT_EMOTION, 0.0
    best_detection = max(
        detections,
        key=lambda det: max(det.get("emotions", {DEFAULT_EMOTION: 0}).values() or [0]),
    )
    emotions = best_detection.get("emotions", {})
    distribution.update({emotion: emotions.get(emotion, 0.0) for emotion in EMOTION_ORDER})
    top_emotion, top_score = max(emotions.items(), key=lambda item: item[1])
    if mode == "multi" and len(detections) > 1:
        distribution = _empty_distribution()
        for det in detections:
            emo_map = det.get("emotions", {})
            for emotion in EMOTION_ORDER:
                distribution[emotion] += emo_map.get(emotion, 0.0)
        count = len(detections)
        if count:
            distribution = {emotion: value / count for emotion, value in distribution.items()}
        top_emotion, top_score = max(distribution.items(), key=lambda item: item[1])
    return distribution, top_emotion, top_score


def _summaries_from_detections(detections: List[Dict]) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for det in detections:
        emotions = det.get("emotions", {})
        if not emotions:
            continue
        top_emotion, top_score = max(emotions.items(), key=lambda item: item[1])
        summaries.append(
            {
                "emotion": top_emotion,
                "score": top_score,
                "box": det.get("box"),
            }
        )
    summaries.sort(key=lambda item: item["score"], reverse=True)
    return summaries


def _update_history(history: List[Dict[str, float]], emotion: str, score: float, timestamp: float) -> List[Dict[str, float]]:
    updated = list(history or [])
    updated.append({"ts": timestamp, "emotion": emotion, "score": score})
    cutoff = timestamp - MAX_HISTORY_SECONDS
    updated = [item for item in updated if item["ts"] >= cutoff]
    return updated


def _process_frame(
    frame: np.ndarray | None,
    history: List[Dict[str, float]] | None,
    track_state: Dict[str, Any] | None,
    detection_mode: str | None,
    sensitivity: float | None,
    smoothed_distribution: Dict[str, float] | None,
    min_play_seconds: float | None,
):
    timestamp = time.time()
    history = history or []
    track_state = track_state or {}
    smoothed_distribution = smoothed_distribution or _empty_distribution()
    face_summaries: List[Dict[str, Any]] = []
    active_mode = (detection_mode or DEFAULT_MODE).lower()
    if active_mode not in {"single", "multi"}:
        active_mode = DEFAULT_MODE
    try:
        active_threshold = float(sensitivity)
    except (TypeError, ValueError):
        active_threshold = CONFIDENCE_THRESHOLD
    active_threshold = max(SENSITIVITY_MIN, min(SENSITIVITY_MAX, active_threshold))
    try:
        min_play = max(5.0, float(min_play_seconds))
    except (TypeError, ValueError):
        min_play = MIN_PLAY_SECONDS_DEFAULT
    if frame is None:
        distribution = _empty_distribution()
        emotion = DEFAULT_EMOTION
        confidence = 0.0
        annotated = _annotate_frame(None, emotion, confidence, face_summaries)
        history = _update_history(history, emotion, confidence, timestamp)
        track_state, track_changed, _ = _select_track(emotion, track_state, min_play, timestamp)
        player_value = _build_soundcloud_embed(emotion, track_state) if track_changed else gr.update()
        smoothed_distribution = _smooth_distribution(smoothed_distribution, distribution)
        return (
            annotated,
            _build_emotion_card(emotion, confidence),
            _build_pie_chart(distribution),
            player_value,
            _build_line_chart(history),
            "尚未讀取到影像，請把臉對準鏡頭喔～。",
            history,
            track_state,
            smoothed_distribution,
        )

    frame_rgb = frame.astype("uint8")
    frame_for_detection = _enhance_frame(frame_rgb)
    detections = _detector.detect_emotions(frame_for_detection)
    ensemble_detections = _apply_ensemble(detections, frame_for_detection)
    distribution, top_emotion, top_score = _aggregate_emotions(ensemble_detections, active_mode)
    face_summaries = _summaries_from_detections(ensemble_detections)
    smoothed_distribution = _smooth_distribution(smoothed_distribution, distribution)
    smooth_top_emotion, smooth_top_score = max(
        smoothed_distribution.items(),
        key=lambda item: item[1],
    )
    status_prefix = "多人平均" if active_mode == "multi" else "主要"
    status = f"{status_prefix}情緒：{EMOTION_DISPLAY_NAMES.get(smooth_top_emotion, smooth_top_emotion)}（{smooth_top_score*100:.1f}%）"
    supported_emotion = smooth_top_emotion if smooth_top_emotion in EMOTION_PRESETS else DEFAULT_EMOTION
    selected_emotion = supported_emotion if smooth_top_score >= active_threshold else DEFAULT_EMOTION
    if smooth_top_score < active_threshold:
        status = f"信心低於 {int(active_threshold*100)}%，切換為平靜清單。"
    elif smooth_top_emotion not in EMOTION_PRESETS:
        status = "偵測到未支援的情緒，切換為平靜清單。"
    if face_summaries and len(face_summaries) > 1:
        face_lines = [
            f"{idx}.{EMOTION_DISPLAY_NAMES.get(item['emotion'], item['emotion'])} {item['score']*100:.1f}%"
            for idx, item in enumerate(face_summaries, start=1)
        ]
        status += "\n\n多臉偵測：" + " ｜ ".join(face_lines)
    annotated = _annotate_frame(frame_rgb, selected_emotion, smooth_top_score, face_summaries)
    history = _update_history(history, selected_emotion, smooth_top_score, timestamp)
    track_state, track_changed, remaining_lock = _select_track(
        selected_emotion,
        track_state,
        min_play,
        timestamp,
    )
    player_value = (
        _build_soundcloud_embed(selected_emotion, track_state)
        if track_changed
        else gr.update()
    )
    if remaining_lock > 0:
        status += f"\n\n保持上一首至少 {min_play:.0f} 秒，目前還需 {remaining_lock:.1f} 秒。"
    return (
        annotated,
        _build_emotion_card(selected_emotion, smooth_top_score),
        _build_pie_chart(smoothed_distribution),
        player_value,
        _build_line_chart(history),
        status,
        history,
        track_state,
        smoothed_distribution,
    )


def _process_upload(
    image: np.ndarray | None,
    history: List[Dict[str, float]] | None,
    track_state: Dict[str, Any] | None,
    detection_mode: str | None,
    sensitivity: float | None,
    smoothed_distribution: Dict[str, float] | None,
    min_play_seconds: float | None,
):
    if image is None:
        raise gr.Error("請先上傳一張照片再進行分析。")
    return _process_frame(
        image,
        history,
        track_state,
        detection_mode,
        sensitivity,
        smoothed_distribution,
        min_play_seconds,
    )


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="AI 聽覺情緒 DJ") as demo:
        gr.Markdown(
            """
            # AI 聽覺情緒 DJ
            即時偵測鏡頭情緒，並播出最適合的 SoundCloud 曲目。
            """
        )
        history_state = gr.State([])
        track_state = gr.State({})
        smooth_state = gr.State(_empty_distribution())
        reflection_state = gr.State(None)
        with gr.Tab("即時 Webcam"):
            with gr.Row():
                with gr.Column(scale=1):
                    webcam_input = gr.Image(
                        label="Webcam", sources=["webcam"], streaming=True, type="numpy"
                    )
                    annotated_output = gr.Image(label="AI 標註影像", type="numpy")
                    emotion_card = gr.HTML(label="主要情緒")
                    status_text = gr.Markdown(value="等待影像...")
                    mode_selector = gr.Radio(
                        choices=["single", "multi"],
                        value=DEFAULT_MODE,
                        label="偵測模式",
                        info="單人：取最佳臉；多人：平均所有臉的情緒",
                    )
                    sensitivity_slider = gr.Slider(
                        minimum=SENSITIVITY_MIN,
                        maximum=SENSITIVITY_MAX,
                        step=0.05,
                        value=CONFIDENCE_THRESHOLD,
                        label="情緒敏感度門檻",
                        info="越低越容易切換情緒",
                    )
                    min_play_slider = gr.Slider(
                        minimum=5,
                        maximum=60,
                        step=5,
                        value=MIN_PLAY_SECONDS_DEFAULT,
                        label="最短播放秒數",
                        info="限制換歌頻率，單位：秒",
                    )
                with gr.Column(scale=1):
                    pie_chart = gr.Plot(label="情緒分佈")
                with gr.Column(scale=1):
                    soundcloud_player = gr.HTML(label="SoundCloud 播放器")
            history_plot = gr.Plot(label="情緒變化")
            webcam_input.stream(
                fn=_process_frame,
                inputs=[
                    webcam_input,
                    history_state,
                    track_state,
                    mode_selector,
                    sensitivity_slider,
                    smooth_state,
                    min_play_slider,
                ],
                outputs=[
                    annotated_output,
                    emotion_card,
                    pie_chart,
                    soundcloud_player,
                    history_plot,
                    status_text,
                    history_state,
                    track_state,
                    smooth_state,
                ],
                concurrency_limit=1,
            )
        with gr.Tab("圖片上傳"):
            with gr.Row():
                with gr.Column(scale=1):
                    upload_input = gr.Image(label="上傳圖片", type="numpy")
                    analyze_btn = gr.Button("分析圖片")
                with gr.Column(scale=2):
                    uploaded_annotated = gr.Image(label="分析結果", type="numpy")
                    uploaded_emotion = gr.HTML(label="辨識情緒")
                    uploaded_status = gr.Markdown()
            with gr.Row():
                upload_pie = gr.Plot(label="情緒分佈")
                upload_soundcloud = gr.HTML(label="SoundCloud 播放器")
                upload_history = gr.Plot(label="20 秒走勢")
            analyze_btn.click(
                fn=_process_upload,
                inputs=[
                    upload_input,
                    history_state,
                    track_state,
                    mode_selector,
                    sensitivity_slider,
                    smooth_state,
                    min_play_slider,
                ],
                outputs=[
                    uploaded_annotated,
                    uploaded_emotion,
                    upload_pie,
                    upload_soundcloud,
                    upload_history,
                    uploaded_status,
                    history_state,
                    track_state,
                    smooth_state,
                ],
            )
        with gr.Tab("AI 音樂生成實驗室"):
            gr.Markdown("""
            ### 依據圖片 + 情緒打造專屬配樂
            上傳一張場景照片，系統會：
            1. 擷取圖片情緒與背景敘述
            2. 透過選定的 LLM（Groq / Gemini）進行 Writer / Reviewer 反思
            3. 呼叫 Hugging Face MusicGen 產出 30 秒配樂
            """)
            music_image = gr.Image(
                label="上傳或拍攝圖片",
                type="numpy",
                sources=["upload", "webcam"],
            )
            music_button = gr.Button("生成專屬音樂", variant="primary")
            music_llm_selector = gr.Dropdown(
                label="Writer / Reviewer 模型",
                choices=list(LLM_PRESETS.keys()),
                value=DEFAULT_LLM_CHOICE,
                info="選擇使用 Groq 或 Gemini 進行文字提示生成",
            )
            music_model_selector = gr.Dropdown(
                label="MusicGen 模型",
                choices=list(MUSIC_MODEL_PRESETS.keys()),
                value=DEFAULT_MUSIC_MODEL_CHOICE,
                info="Small：1.5B 快速泛用｜Medium：3.3B 豐富層次（較吃 VRAM）",
            )
            music_style = gr.Textbox(
                label="自訂風格（可留空）",
                placeholder="例：cyberpunk synthwave with glitchy drums",
                lines=2,
            )
            with gr.Row():
                music_seed = gr.Number(
                    label="Seed（預設每次隨機，鎖定後固定）",
                    value=random.randint(0, SEED_MAX),
                    precision=0,
                    minimum=0,
                    maximum=SEED_MAX,
                )
                random_seed_btn = gr.Button("🎲 新隨機", size="sm")
                seed_lock = gr.Checkbox(label="🔒 鎖定 Seed", value=False)
            with gr.Row():
                use_reflection = gr.Checkbox(label="啟用 Reflection", value=True)
                reflection_lock = gr.Checkbox(label="🔒 鎖定 Reflection 回應", value=False)
            with gr.Row():
                music_emotion = gr.Textbox(label="情緒摘要", lines=2)
                music_scene = gr.Textbox(label="場景描述", lines=2)
            with gr.Row():
                music_scene_details = gr.Markdown(label="場景細節分組")
                music_style_tags = gr.Markdown(label="視覺風格標籤")
            with gr.Row():
                music_draft = gr.Textbox(label="Composer 初稿", lines=6)
                music_feedback = gr.Textbox(label="Producer 建議", lines=6)
            music_refined = gr.Textbox(label="最終音樂提示", lines=6)
            with gr.Row():
                music_prompt_mix = gr.Markdown(label="提示詞組成")
                music_style_hint = gr.Markdown(label="音樂風格預測")
            music_audio = gr.Audio(label="AI 生成音樂", type="numpy", interactive=False)
            music_status = gr.Markdown()
            random_seed_btn.click(
                fn=lambda: (random.randint(0, SEED_MAX), False),
                inputs=[],
                outputs=[music_seed, seed_lock],
            )
            use_reflection.change(
                fn=lambda enabled: gr.update(value=False, interactive=False)
                if not enabled
                else gr.update(interactive=True),
                inputs=[use_reflection],
                outputs=[reflection_lock],
            )
            music_button.click(
                fn=_generate_music_session,
                inputs=[
                    music_image,
                    music_llm_selector,
                    music_model_selector,
                    music_style,
                    music_seed,
                    seed_lock,
                    use_reflection,
                    reflection_lock,
                    reflection_state,
                ],
                outputs=[
                    music_emotion,
                    music_scene,
                    music_draft,
                    music_feedback,
                    music_refined,
                    music_scene_details,
                    music_style_tags,
                    music_prompt_mix,
                    music_style_hint,
                    music_audio,
                    music_status,
                    music_seed,
                    reflection_state,
                ],
            )
        with gr.Tab("播放清單管理"):
            gr.Markdown(
                """
                ### 將 SoundCloud Embed 匯入情緒播放清單
                貼上 SoundCloud 分享 embed 程式碼，解析後即可指定情緒、查看現有清單並進行刪除管理。
                """
            )
            initial_rows, initial_md, initial_choices = _get_playlist_view_data(DEFAULT_EMOTION)
            with gr.Row():
                with gr.Column(scale=6):
                    playlist_embed = gr.Textbox(
                        label="SoundCloud Embed 程式碼",
                        lines=6,
                        placeholder="將 iframe + 說明區塊完整貼上",
                    )
                    with gr.Row():
                        playlist_title = gr.Textbox(label="曲目標題", lines=1)
                        playlist_track_id = gr.Textbox(
                            label="SoundCloud Track/Playlist ID",
                            lines=1,
                            placeholder="例如 tracks/123456789 或 playlists/987654321",
                        )
                    playlist_emotion = gr.Dropdown(
                        label="加入情緒",
                        choices=list(EMOTION_PRESETS.keys()),
                        value=DEFAULT_EMOTION,
                    )
                    playlist_parse_status = gr.Markdown()
                    playlist_add_status = gr.Markdown()
                    with gr.Row():
                        parse_embed_btn = gr.Button("解析 Embed")
                        add_to_playlist_btn = gr.Button("加入播放清單", variant="secondary")
                with gr.Column(scale=4):
                    playlist_view_emotion = gr.Dropdown(
                        label="瀏覽情緒播放清單",
                        choices=list(EMOTION_PRESETS.keys()),
                        value=DEFAULT_EMOTION,
                    )
                    playlist_refresh_btn = gr.Button("重新整理清單", size="sm")
                    playlist_tracks_table = gr.Dataframe(
                        headers=["序號", "標題", "Track ID"],
                        datatype=["number", "str", "str"],
                        value=initial_rows,
                        interactive=False,
                        label="曲目概覽",
                    )
                    playlist_tracks_markdown = gr.Markdown(value=initial_md)
                    playlist_delete_dropdown = gr.Dropdown(
                        label="選擇要刪除的 Track ID",
                        choices=initial_choices,
                        value=None,
                    )
                    delete_track_btn = gr.Button("刪除選定曲目", variant="stop")
                    playlist_delete_status = gr.Markdown()
            parse_embed_btn.click(
                fn=_handle_embed_parse,
                inputs=[playlist_embed],
                outputs=[playlist_title, playlist_track_id, playlist_parse_status],
            )
            add_to_playlist_btn.click(
                fn=_handle_embed_add,
                inputs=[
                    playlist_embed,
                    playlist_title,
                    playlist_track_id,
                    playlist_emotion,
                    playlist_view_emotion,
                ],
                outputs=[
                    playlist_title,
                    playlist_track_id,
                    playlist_add_status,
                    playlist_tracks_table,
                    playlist_tracks_markdown,
                    playlist_delete_dropdown,
                ],
            )
            playlist_view_emotion.change(
                fn=_handle_playlist_view_refresh,
                inputs=[playlist_view_emotion],
                outputs=[playlist_tracks_table, playlist_tracks_markdown, playlist_delete_dropdown],
            )
            playlist_refresh_btn.click(
                fn=_handle_playlist_view_refresh,
                inputs=[playlist_view_emotion],
                outputs=[playlist_tracks_table, playlist_tracks_markdown, playlist_delete_dropdown],
            )
            delete_track_btn.click(
                fn=_handle_playlist_delete,
                inputs=[playlist_view_emotion, playlist_delete_dropdown],
                outputs=[
                    playlist_delete_status,
                    playlist_tracks_table,
                    playlist_tracks_markdown,
                    playlist_delete_dropdown,
                ],
            )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI 聽覺情緒 DJ")
    parser.add_argument("--share", action="store_true", help="啟用 Gradio 公開分享連結")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    demo = build_interface()
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
