from __future__ import annotations

import argparse
import random

import gradio as gr
from dotenv import load_dotenv

from emotion_pipeline import empty_distribution, process_frame, process_upload
from music_lab import generate_music_session
from playlist_utils import (
    get_confidence_threshold,
    get_default_emotion,
    get_emotion_presets,
    get_playlist_view_data,
    handle_embed_add,
    handle_embed_parse,
    handle_playlist_delete,
    handle_playlist_view_refresh,
)
from settings import (
    DEFAULT_LLM_CHOICE,
    DEFAULT_MODE,
    DEFAULT_MUSIC_MODEL_CHOICE,
    LLM_PRESETS,
    MIN_PLAY_SECONDS_DEFAULT,
    MUSIC_MODEL_PRESETS,
    SENSITIVITY_MAX,
    SENSITIVITY_MIN,
    SEED_MAX,
)


load_dotenv()


def build_interface() -> gr.Blocks:
    emotion_presets = get_emotion_presets()
    emotion_choices = list(emotion_presets.keys())
    default_emotion = get_default_emotion()
    initial_rows, initial_md, initial_choices = get_playlist_view_data(default_emotion)

    with gr.Blocks(title="AI 聽覺情緒 DJ") as demo:
        gr.Markdown(
            """
            # AI 聽覺情緒 DJ
            即時偵測鏡頭情緒，並播出最適合的 SoundCloud 曲目。
            """
        )
        history_state = gr.State([])
        track_state = gr.State({})
        smooth_state = gr.State(empty_distribution())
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
                        value=get_confidence_threshold(),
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
                fn=process_frame,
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
                fn=process_upload,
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
            gr.Markdown(
                """
                ### 依據圖片 + 情緒打造專屬配樂
                上傳一張場景照片，系統會：
                1. 擷取圖片情緒與背景敘述
                2. 透過選定的 LLM（Groq / Gemini）進行 Writer / Reviewer 反思
                3. 呼叫 Hugging Face MusicGen 產出 30 秒配樂
                """
            )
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
                info="Small：1.5B 快速泛用｜Medium：3.3B 豐富層次",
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
                fn=generate_music_session,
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
                        choices=emotion_choices,
                        value=default_emotion,
                    )
                    playlist_parse_status = gr.Markdown()
                    playlist_add_status = gr.Markdown()
                    with gr.Row():
                        parse_embed_btn = gr.Button("解析 Embed")
                        add_to_playlist_btn = gr.Button("加入播放清單", variant="secondary")
                with gr.Column(scale=4):
                    playlist_view_emotion = gr.Dropdown(
                        label="瀏覽情緒播放清單",
                        choices=emotion_choices,
                        value=default_emotion,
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
                fn=handle_embed_parse,
                inputs=[playlist_embed],
                outputs=[playlist_title, playlist_track_id, playlist_parse_status],
            )
            add_to_playlist_btn.click(
                fn=handle_embed_add,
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
                fn=handle_playlist_view_refresh,
                inputs=[playlist_view_emotion],
                outputs=[playlist_tracks_table, playlist_tracks_markdown, playlist_delete_dropdown],
            )
            playlist_refresh_btn.click(
                fn=handle_playlist_view_refresh,
                inputs=[playlist_view_emotion],
                outputs=[playlist_tracks_table, playlist_tracks_markdown, playlist_delete_dropdown],
            )
            delete_track_btn.click(
                fn=handle_playlist_delete,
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
