from __future__ import annotations

import random
import time
import warnings
from typing import Any, Dict, List, Tuple
from urllib.parse import quote_plus

import cv2
import gradio as gr
import matplotlib
import numpy as np
import plotly.graph_objects as go
from fer.fer import FER

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from settings import (
    DEFAULT_MODE,
    EMOTION_DISPLAY_NAMES,
    MAX_HISTORY_SECONDS,
    MIN_PLAY_SECONDS_DEFAULT,
    SENSITIVITY_MAX,
    SENSITIVITY_MIN,
    SMOOTHING_ALPHA,
    WEB_CAM_RESOLUTION,
)
from playlist_utils import (
    get_confidence_threshold,
    get_default_emotion,
    get_emotion_order,
    get_emotion_presets,
)

try:
    from deepface import DeepFace  # type: ignore[import]
except Exception as exc:  # pragma: no cover
    DeepFace = None
    warnings.warn(
        f"DeepFace 無法載入，將僅使用 FER/CK+：{exc}",
        RuntimeWarning,
    )

try:
    _detector = FER(mtcnn=True)
except Exception:  # pragma: no cover
    _detector = FER()

try:
    _ckplus_detector = FER(mtcnn=True, emotion_model="ck+")
except Exception:  # pragma: no cover
    _ckplus_detector = None

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "Noto Sans CJK TC",
    "SimHei",
    "PMingLiU",
    "DejaVu Sans",
]


def blank_frame() -> np.ndarray:
    height, width = WEB_CAM_RESOLUTION[1], WEB_CAM_RESOLUTION[0]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 20)
    return canvas


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return b, g, r


def empty_distribution() -> Dict[str, float]:
    return {emotion: 0.0 for emotion in get_emotion_order()}


def enhance_frame(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        return frame
    yuv = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(yuv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y = clahe.apply(y)
    merged = cv2.merge((y, cr, cb))
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB)


def smooth_distribution(
    previous: Dict[str, float] | None,
    current: Dict[str, float],
    alpha: float = SMOOTHING_ALPHA,
) -> Dict[str, float]:
    previous = previous or empty_distribution()
    blended: Dict[str, float] = {}
    for emotion in get_emotion_order():
        prev_val = previous.get(emotion, 0.0)
        cur_val = current.get(emotion, 0.0)
        blended[emotion] = alpha * cur_val + (1 - alpha) * prev_val
    total = sum(blended.values())
    if total > 0:
        blended = {emotion: value / total for emotion, value in blended.items()}
    return blended


def normalize_distribution(emotions: Dict[str, float]) -> Dict[str, float]:
    normalized = {emotion: float(emotions.get(emotion, 0.0) or 0.0) for emotion in get_emotion_order()}
    total = sum(normalized.values())
    if total > 0:
        normalized = {emotion: value / total for emotion, value in normalized.items()}
    return normalized


def average_distributions(distributions: List[Dict[str, float]]) -> Dict[str, float]:
    if not distributions:
        return empty_distribution()
    fused = empty_distribution()
    for dist in distributions:
        for emotion in get_emotion_order():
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
    return normalize_distribution(emotions)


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
    return normalize_distribution(mapped)


def ensemble_face_distribution(face_rgb: np.ndarray, base_distribution: Dict[str, float]) -> Dict[str, float]:
    distributions = [base_distribution]
    ck_dist = _ckplus_distribution(face_rgb)
    if ck_dist:
        distributions.append(ck_dist)
    deepface_dist = _deepface_distribution(face_rgb)
    if deepface_dist:
        distributions.append(deepface_dist)
    return average_distributions(distributions)


def apply_ensemble(detections: List[Dict], frame_rgb: np.ndarray) -> List[Dict[str, Any]]:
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
        base_distribution = normalize_distribution(det.get("emotions", {}))
        fused_distribution = ensemble_face_distribution(face_rgb, base_distribution)
        fused_detections.append({"box": box, "emotions": fused_distribution})
    return fused_detections


def aggregate_emotions(detections: List[Dict], mode: str) -> Tuple[Dict[str, float], str, float]:
    distribution = empty_distribution()
    default_emotion = get_default_emotion()
    if not detections:
        return distribution, default_emotion, 0.0
    best_detection = max(
        detections,
        key=lambda det: max(det.get("emotions", {default_emotion: 0}).values() or [0]),
    )
    emotions = best_detection.get("emotions", {})
    distribution.update({emotion: emotions.get(emotion, 0.0) for emotion in get_emotion_order()})
    top_emotion, top_score = max(emotions.items(), key=lambda item: item[1])
    if mode == "multi" and len(detections) > 1:
        distribution = empty_distribution()
        for det in detections:
            emo_map = det.get("emotions", {})
            for emotion in get_emotion_order():
                distribution[emotion] += emo_map.get(emotion, 0.0)
        count = len(detections)
        if count:
            distribution = {emotion: value / count for emotion, value in distribution.items()}
        top_emotion, top_score = max(distribution.items(), key=lambda item: item[1])
    return distribution, top_emotion, top_score


def summaries_from_detections(detections: List[Dict]) -> List[Dict[str, Any]]:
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


def update_history(history: List[Dict[str, float]], emotion: str, score: float, timestamp: float) -> List[Dict[str, float]]:
    updated = list(history or [])
    updated.append({"ts": timestamp, "emotion": emotion, "score": score})
    cutoff = timestamp - MAX_HISTORY_SECONDS
    updated = [item for item in updated if item["ts"] >= cutoff]
    return updated


def select_track(
    emotion: str,
    track_state: Dict[str, Any] | None,
    min_play_seconds: float,
    now: float,
) -> Tuple[Dict[str, Any], bool, float]:
    presets = get_emotion_presets()
    track_state = track_state or {}
    current_emotion = track_state.get("emotion")
    track_url = track_state.get("track_url")
    locked_until = float(track_state.get("locked_until", 0.0) or 0.0)
    if current_emotion == emotion and track_url:
        return track_state, False, 0.0
    if track_url and locked_until and now < locked_until:
        return track_state, False, locked_until - now
    preset = presets[emotion]
    track = random.choice(preset.tracks)
    updated = {
        "emotion": emotion,
        "track_url": track.embed_url,
        "track_title": track.title,
        "last_changed": now,
        "locked_until": now + max(min_play_seconds, 0.0),
    }
    return updated, True, 0.0


def build_soundcloud_embed(emotion: str, track_state: Dict[str, str]) -> str:
    presets = get_emotion_presets()
    preset = presets[emotion]
    encoded_url = quote_plus(track_state.get("track_url", preset.tracks[0].embed_url))
    title = track_state.get("track_title", preset.tracks[0].title)
    color = preset.color.lstrip("#") or "ff5500"
    return f"""
    <iframe width="100%" height="320" scrolling="no" frameborder="no" allow="autoplay"
        src="https://w.soundcloud.com/player/?url={encoded_url}&color=%23{color}&auto_play=true&hide_related=true&show_comments=false&show_user=false&show_reposts=false&show_teaser=false&visual=true">
    </iframe>
    <div style="font-size:0.9rem;text-align:center;margin-top:4px;">來源：SoundCloud · {title}</div>
    """


def build_pie_chart(distribution: Dict[str, float]) -> go.Figure:
    presets = get_emotion_presets()
    values = [distribution.get(emotion, 0.0) for emotion in get_emotion_order()]
    if sum(values) == 0:
        values = [1 for _ in get_emotion_order()]
    colors = [presets[emotion].color for emotion in get_emotion_order()]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=[EMOTION_DISPLAY_NAMES.get(e, e) for e in get_emotion_order()],
                values=values,
                marker=dict(colors=colors, line=dict(color="#ffffff", width=1)),
                hole=0.45,
            )
        ]
    )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), title="當前情緒分佈")
    return fig


def build_line_chart(history: List[Dict[str, float]]):
    presets = get_emotion_presets()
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
        colors = [presets[item["emotion"]].color for item in history]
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


def build_emotion_card(emotion: str, confidence: float) -> str:
    presets = get_emotion_presets()
    preset = presets[emotion]
    display_name = EMOTION_DISPLAY_NAMES.get(emotion, emotion)
    return f"""
    <div style="padding:24px;background:{preset.color};color:#0b1525;text-align:center;font-weight:700;font-size:2.4rem;border-radius:12px;">
        <div>{display_name}</div>
        <div style="font-size:1.2rem;margin-top:4px;">信心 {confidence*100:.1f}% · {preset.label}</div>
    </div>
    """


def annotate_frame(
    frame: np.ndarray | None,
    emotion: str,
    confidence: float,
    face_summaries: List[Dict[str, Any]] | None = None,
) -> np.ndarray:
    presets = get_emotion_presets()
    if frame is None:
        frame = blank_frame()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    overlay = bgr_frame.copy()
    color = hex_to_bgr(presets[emotion].color)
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
            reference_emotion = summary["emotion"] if summary["emotion"] in presets else get_default_emotion()
            box_color = hex_to_bgr(presets[reference_emotion].color)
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


def process_frame(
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
    smoothed_distribution = smoothed_distribution or empty_distribution()
    face_summaries: List[Dict[str, Any]] = []
    active_mode = (detection_mode or DEFAULT_MODE).lower()
    if active_mode not in {"single", "multi"}:
        active_mode = DEFAULT_MODE
    try:
        active_threshold = float(sensitivity)
    except (TypeError, ValueError):
        active_threshold = get_confidence_threshold()
    active_threshold = max(SENSITIVITY_MIN, min(SENSITIVITY_MAX, active_threshold))
    try:
        min_play = max(5.0, float(min_play_seconds))
    except (TypeError, ValueError):
        min_play = MIN_PLAY_SECONDS_DEFAULT
    default_emotion = get_default_emotion()
    if frame is None:
        distribution = empty_distribution()
        emotion = default_emotion
        confidence = 0.0
        annotated = annotate_frame(None, emotion, confidence, face_summaries)
        history = update_history(history, emotion, confidence, timestamp)
        track_state, track_changed, _ = select_track(emotion, track_state, min_play, timestamp)
        player_value = build_soundcloud_embed(emotion, track_state) if track_changed else gr.update()
        smoothed_distribution = smooth_distribution(smoothed_distribution, distribution)
        return (
            annotated,
            build_emotion_card(emotion, confidence),
            build_pie_chart(distribution),
            player_value,
            build_line_chart(history),
            "尚未讀取到影像，請把臉對準鏡頭喔～。",
            history,
            track_state,
            smoothed_distribution,
        )

    frame_rgb = frame.astype("uint8")
    frame_for_detection = enhance_frame(frame_rgb)
    detections = _detector.detect_emotions(frame_for_detection)
    ensemble_detections = apply_ensemble(detections, frame_for_detection)
    distribution, top_emotion, top_score = aggregate_emotions(ensemble_detections, active_mode)
    face_summaries = summaries_from_detections(ensemble_detections)
    smoothed_distribution = smooth_distribution(smoothed_distribution, distribution)
    smooth_top_emotion, smooth_top_score = max(
        smoothed_distribution.items(),
        key=lambda item: item[1],
    )
    status_prefix = "多人平均" if active_mode == "multi" else "主要"
    status = f"{status_prefix}情緒：{EMOTION_DISPLAY_NAMES.get(smooth_top_emotion, smooth_top_emotion)}（{smooth_top_score*100:.1f}%）"
    presets = get_emotion_presets()
    supported_emotion = smooth_top_emotion if smooth_top_emotion in presets else default_emotion
    selected_emotion = supported_emotion if smooth_top_score >= active_threshold else default_emotion
    if smooth_top_score < active_threshold:
        status = f"信心低於 {int(active_threshold*100)}%，切換為平靜清單。"
    elif smooth_top_emotion not in presets:
        status = "偵測到未支援的情緒，切換為平靜清單。"
    if face_summaries and len(face_summaries) > 1:
        face_lines = [
            f"{idx}.{EMOTION_DISPLAY_NAMES.get(item['emotion'], item['emotion'])} {item['score']*100:.1f}%"
            for idx, item in enumerate(face_summaries, start=1)
        ]
        status += "\n\n多臉偵測：" + " ｜ ".join(face_lines)
    annotated = annotate_frame(frame_rgb, selected_emotion, smooth_top_score, face_summaries)
    history = update_history(history, selected_emotion, smooth_top_score, timestamp)
    track_state, track_changed, remaining_lock = select_track(
        selected_emotion,
        track_state,
        min_play,
        timestamp,
    )
    player_value = (
        build_soundcloud_embed(selected_emotion, track_state)
        if track_changed
        else gr.update()
    )
    if remaining_lock > 0:
        status += f"\n\n保持上一首至少 {min_play:.0f} 秒，目前還需 {remaining_lock:.1f} 秒。"
    return (
        annotated,
        build_emotion_card(selected_emotion, smooth_top_score),
        build_pie_chart(smoothed_distribution),
        player_value,
        build_line_chart(history),
        status,
        history,
        track_state,
        smoothed_distribution,
    )


def process_upload(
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
    return process_frame(
        image,
        history,
        track_state,
        detection_mode,
        sensitivity,
        smoothed_distribution,
        min_play_seconds,
    )


def summarize_emotion_for_prompt(image: np.ndarray) -> str:
    enhanced = enhance_frame(image.astype("uint8"))
    detections = _detector.detect_emotions(enhanced)
    ensemble_detections = apply_ensemble(detections, enhanced)
    distribution, top_emotion, top_score = aggregate_emotions(ensemble_detections, "single")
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
    display_map = get_emotion_presets()
    dominant = descriptors.get(top_emotion, "calm neutral atmosphere")
    extra = ", ".join(
        f"{EMOTION_DISPLAY_NAMES.get(emotion, emotion)} {value*100:.0f}%"
        for emotion, value in distribution.items()
        if value >= 0.15 and emotion in display_map
    )
    return f"{dominant}; emotion breakdown: {extra or 'neutral focus'}"


__all__ = [
    "annotate_frame",
    "apply_ensemble",
    "build_emotion_card",
    "build_line_chart",
    "build_pie_chart",
    "build_soundcloud_embed",
    "empty_distribution",
    "enhance_frame",
    "process_frame",
    "process_upload",
    "select_track",
    "summarize_emotion_for_prompt",
]
