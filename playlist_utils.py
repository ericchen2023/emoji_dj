from __future__ import annotations

import importlib
import json
import re
from typing import Any, Dict, List, Tuple
from urllib.parse import unquote

import gradio as gr

from settings import EMOTION_DISPLAY_NAMES, PLAYLIST_PATH

import playlist as playlist_module

EMOTION_PRESETS = playlist_module.EMOTION_PRESETS
EMOTION_ORDER = playlist_module.EMOTION_ORDER
CONFIDENCE_THRESHOLD = playlist_module.CONFIDENCE_THRESHOLD
DEFAULT_EMOTION = playlist_module.DEFAULT_EMOTION


def reload_playlist_data() -> None:
    global playlist_module, EMOTION_PRESETS, EMOTION_ORDER, CONFIDENCE_THRESHOLD, DEFAULT_EMOTION
    playlist_module = importlib.reload(playlist_module)
    EMOTION_PRESETS = playlist_module.EMOTION_PRESETS
    EMOTION_ORDER = playlist_module.EMOTION_ORDER
    CONFIDENCE_THRESHOLD = playlist_module.CONFIDENCE_THRESHOLD
    DEFAULT_EMOTION = playlist_module.DEFAULT_EMOTION


def get_emotion_presets():
    return EMOTION_PRESETS


def get_emotion_order() -> List[str]:
    return EMOTION_ORDER


def get_confidence_threshold() -> float:
    return CONFIDENCE_THRESHOLD


def get_default_emotion() -> str:
    return DEFAULT_EMOTION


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


def append_track_to_playlist_file(emotion_key: str, title: str, track_id: str) -> None:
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
    reload_playlist_data()


def delete_track_from_playlist_file(emotion_key: str, track_id: str) -> None:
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
    reload_playlist_data()


def get_playlist_view_data(emotion_choice: str | None) -> Tuple[List[List[Any]], str, List[str]]:
    reload_playlist_data()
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


def parse_soundcloud_embed(embed_html: str) -> Tuple[str, str]:
    if not embed_html or "soundcloud" not in embed_html.lower():
        raise ValueError("請貼上 SoundCloud embed 程式碼。")
    url_match = re.search(r"url=([^&\"']+)", embed_html)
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


def handle_embed_parse(embed_html: str) -> Tuple[str, str, str]:
    if not (embed_html or "").strip():
        raise gr.Error("請貼上 SoundCloud embed 程式碼。")
    try:
        title, track_id = parse_soundcloud_embed(embed_html)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    status = f"已解析：**{title}** （{track_id}）"
    return title, track_id, status


def handle_embed_add(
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
            parsed_title, parsed_id = parse_soundcloud_embed(embed_html)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        title = title or parsed_title
        normalized_id = normalized_id or parsed_id
    try:
        append_track_to_playlist_file(emotion_choice, title, normalized_id)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    pretty_name = EMOTION_DISPLAY_NAMES.get(emotion_choice, emotion_choice)
    status = f"✅ 已將 **{title}** 加入 {pretty_name} 播放清單（{normalized_id}）。"
    rows, markdown, choices = get_playlist_view_data(view_emotion or emotion_choice)
    dropdown_update = gr.update(choices=choices, value=None)
    return title, normalized_id, status, rows, markdown, dropdown_update


def handle_playlist_view_refresh(emotion_choice: str | None) -> Tuple[List[List[Any]], str, Any]:
    rows, markdown, choices = get_playlist_view_data(emotion_choice)
    dropdown_update = gr.update(choices=choices, value=None)
    return rows, markdown, dropdown_update


def handle_playlist_delete(
    emotion_choice: str | None,
    track_id_choice: str | None,
) -> Tuple[str, List[List[Any]], str, Any]:
    if not emotion_choice:
        raise gr.Error("請先選擇情緒分類。")
    if not track_id_choice:
        raise gr.Error("請先選擇要刪除的 Track ID。")
    try:
        delete_track_from_playlist_file(emotion_choice, track_id_choice)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    rows, markdown, choices = get_playlist_view_data(emotion_choice)
    dropdown_update = gr.update(choices=choices, value=None)
    pretty_name = EMOTION_DISPLAY_NAMES.get(emotion_choice, emotion_choice)
    status = f"🗑️ 已從 {pretty_name} 清單移除 Track {track_id_choice}。"
    return status, rows, markdown, dropdown_update
