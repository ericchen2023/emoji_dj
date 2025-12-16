from __future__ import annotations

import os
import random
import re
import threading
from typing import Any, Dict, List, Tuple

import cv2
import google.generativeai as genai
import gradio as gr
import numpy as np
import torch
from PIL import Image
from groq import Groq
from transformers import (
    AutoProcessor,
    BlipForConditionalGeneration,
    BlipProcessor,
    MusicgenForConditionalGeneration,
)

from emotion_pipeline import summarize_emotion_for_prompt
from settings import (
    CAPTION_MODEL_ID,
    DEFAULT_LLM_CHOICE,
    DEFAULT_MUSIC_MODEL_CHOICE,
    LLM_PRESETS,
    MAX_MUSIC_TOKENS,
    MUSIC_MODEL_PRESETS,
    MUSIC_PREVIEW_SECONDS,
    SEED_MAX,
)

CAPTION_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MUSIC_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_caption_processor: BlipProcessor | None = None
_caption_model: BlipForConditionalGeneration | None = None
_caption_lock = threading.Lock()
_music_processors: Dict[str, AutoProcessor] = {}
_music_models: Dict[str, MusicgenForConditionalGeneration] = {}
_music_lock = threading.Lock()
_gemini_configured = False

WRITER_SYSTEM_PROMPT = """你是一位實驗派影音配樂作曲家，專長把強烈情緒轉成大膽的聲音敘事。請直接產出可給 MusicGen 的精煉提示，務必具體、帶強烈情緒意象、具對比與創意。遵循下列輸出格式與指令（用簡短片語，避免廢話）：\n1) Summary：一句話情緒與畫面。\n2) Tempo：BPM 範圍 + 拍號 + 身體感（心跳/呼吸節奏）。\n3) Key/Mode：調性或調式，交代張力（陰鬱/光亮/詭譎）。\n4) Main Motif：主旋律/主音色與演奏法，寫情緒表情詞（撕裂/呢喃/怒吼）。\n5) Layers/Mix：鼓/貝斯/和聲/環境層質感（飽和/毛邊/乾淨），頻段重心，立體聲寬度與顆粒感。\n6) Dynamics/Sections：build-up、drop、break、突發靜默或錯拍，說明情緒升溫/崩落時間點。\n7) Space/FX：混響/延遲/聲像/失真，描繪空間情緒（狹窄壓迫 / 遼闊釋放）。\n8) References：年代/流派或兩種混搭（例：90s trip-hop + modern cinematic），用來加深情緒色彩。\n鼓勵不協和音、極簡 vs 厚牆對比、節奏錯位等手法，但必須服務主情緒。禁止空泛形容詞，只寫可被製作的細節與情緒化感官描述。"""

REVIEWER_SYSTEM_PROMPT = """你是一位毒舌的 A&R + 混音總監，風格與 Writer 完全不同，專責挑錯並拉高創意/情緒張力。請用條列檢視並提出可執行的修改（不要重寫全文）：\n- 情緒與創意：是否有獨特鉤子？仍有陳腔濫調可刪掉嗎？\n- 節奏/調性一致性：BPM/拍號/調式是否明確且合理？是否需律動反差或錯位？\n- 配器與音色：主旋律是否突出？低頻與鼓組占比是否過重/不足？是否缺少對比（厚/薄、乾/濕、柔/刺）？\n- 動態與段落：build/drop/break 是否明確？是否該插入短暫靜默或強烈過門來拉情緒？\n- 混音走向：空間深度、飽和/失真、立體聲像與耳糖（fx/risers/feedback）還能怎麼推？\n最後給 2~3 條「必改」指令，強調情緒強化與辨識度提升。避免空話，只給具體、可操作的改進。"""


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
    candidates: List[str] = []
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
    except Exception as exc:  # pragma: no cover
        message = str(exc).lower()
        if "429" in message or "rate limit" in message:
            raise gr.Error("LLM API 已達流量限制，請稍後再試或切換其他模型。") from exc
        raise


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
    else:
        descriptors.append("colors stay balanced without overpowering the frame")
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
    else:
        descriptors.append("contrast feels moderate with even transitions")
    return "; ".join(descriptors)


def _scene_components(caption: str, attributes: str) -> str:
    text = caption.strip()
    segments = re.split(r"[.;]", text)
    subject = next((s.strip() for s in segments if s.strip()), "")
    background = text[len(subject):].strip(", .;") if subject else ""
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
    if any(key in summary_lower for key in ["happy", "joy", "upbeat"]):
        return "happy"
    if any(key in summary_lower for key in ["sad", "melanch"]):
        return "sad"
    if any(key in summary_lower for key in ["angry", "tense"]):
        return "angry"
    if any(key in summary_lower for key in ["fear", "suspense"]):
        return "fear"
    if any(key in summary_lower for key in ["surprise", "playful"]):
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
    emotion_summary = summarize_emotion_for_prompt(image)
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
    if use_reflection:
        if reflection_lock and cached_reflection:
            draft = cached_reflection.get("draft", "")
            feedback = cached_reflection.get("feedback", "")
            refined = cached_reflection.get("refined", "")
            reflection_record = cached_reflection
        else:
            draft = _invoke_llm(llm_choice, "writer", WRITER_SYSTEM_PROMPT, base_prompt)
            feedback = _invoke_llm(llm_choice, "reviewer", REVIEWER_SYSTEM_PROMPT, draft)
            refinement_request = (
                "以下是我寫的音樂描述：\n"
                f"{draft}\n\n這是製作人的建議：\n{feedback}\n\n"
                "請嚴格依照系統格式重寫：保持 Summary/Tempo/Key/Main Motif/Layers/Mix/Dynamics/Space/References 的段落，語氣更命令式，減少贅字，強調可製作的動作指令、頻段與動態，讓主情緒更強烈且可操作。"
            )
            refined = _invoke_llm(llm_choice, "writer", WRITER_SYSTEM_PROMPT, refinement_request)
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


def generate_music_session(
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
    except Exception as exc:  # pragma: no cover
        raise gr.Error(f"生成音樂時發生問題：{exc}") from exc


__all__ = ["generate_music_session"]
