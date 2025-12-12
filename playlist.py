"""情緒與播放設定對照表。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class TrackInfo:
    title: str
    embed_url: str


@dataclass(frozen=True)
class EmotionPreset:
    """封裝每種情緒的視覺與播放需求。"""

    label: str
    tracks: Tuple[TrackInfo, ...]
    color: str


CONFIDENCE_THRESHOLD: float = 0.55
DEFAULT_EMOTION: str = "neutral"
EMOTION_ORDER = [
    "happy",
    "sad",
    "angry",
    "fear",
    "surprise",
    "neutral",
]


def _track(title: str, track_id: str) -> TrackInfo:
    return TrackInfo(title=title, embed_url=f"https://api.soundcloud.com/{track_id}")


EMOTION_PRESETS: Dict[str, EmotionPreset] = {
    "happy": EmotionPreset(
        label="Happy · Upbeat Pop",
        tracks=(
            _track("AShamaluevMusic - Motion", "tracks/908329105"),
            _track("AShamaluevMusic - Uplifting Pop Rock", "tracks/449008458"),
            _track("AShamaluevMusic - Summer", "tracks/439247739"),
        ),
        color="#FFD166",
    ),

    "sad": EmotionPreset(
        label="Sad · Emotional Piano",
        tracks=(
            _track("Shiloh Dynasty - Novocaine", "tracks/1376165680"),
            _track("Az Iz - Past Lives", "tracks/1084811701"),
        ),
        color="#118AB2",
    ),

    "angry": EmotionPreset(
        label="Angry · Heavy Energy",
        tracks=(
            _track("RoyaltyFreeMetalInstrumentals - Impulse", "tracks/420161756"),
            _track("Luke Williams - Angry Lifting Playlist", "playlists/1497710890"),
            _track("XXXTENTACION - PROUDCATOWNER", "tracks/374459129"),
        ),
        color="#EF476F",
    ),

    "fear": EmotionPreset(
        label="Fear · Dark Ambient",
        tracks=(
            _track("MintWhale - Mystical Forest", "tracks/1023204637"),
            _track("Matstubs - Sing Me To Sleep", "tracks/683844932"),
        ),
        color="#073B4C",
    ),

    "surprise": EmotionPreset(
        label="Surprise · Funk Jazz",
        tracks=(
            _track("Lowtone Music - Funk Jazz", "tracks/1951619959"),
        ),
        color="#06D6A0",
    ),

    "neutral": EmotionPreset(
        label="Neutral · LoFi Chill",
        tracks=(
            _track("Chillhop Music - Fall 2020", "tracks/894198085"),
            _track("Relax Cafe Music - Latte Cafe", "tracks/1436050423"),
            _track("Relax Cafe Music - One More Dream", "tracks/1277209951"),
            _track("Relax Cafe Music BGM - Starlight Night", "tracks/1656657579"),
            _track("Relax Cafe Music BGM - Evening At The Fireplace", "tracks/1656657612"),
        ),
        color="#A8A8A8",
    ),

}
