# AI 聽覺情緒 DJ – 看臉色放音樂

AI 透過即時攝影機解析臉部情緒，搭配 SoundCloud 播放清單與本地 MusicGen，自動切換背景音樂或產生 30 秒專屬配樂。本文件為最終提交版 README，完整記錄功能、架構與操作方式。

## 1. 專案概覽

- 即時情緒偵測：結合 OpenCV、FER、MTCNN、DeepFace 投票與指數平滑，1.2 秒更新情緒，並以 Plotly 圓餅 + 折線展示。
- 情緒音樂播放器：依情緒從對應 SoundCloud 播放池中抽曲，支援音量冷卻與模式切換（單人 / 多人平均）。
- AI 音樂生成實驗室：整合 BLIP 場景敘述、情緒摘要、Groq / Gemini Reflection、MusicGen Small / Medium，支援 Seed 以及 Reflection 鎖定。
- Playlist 管理：全新的「播放清單管理」分頁可貼上 SoundCloud Embed、解析曲目、指定情緒、檢視既有清單並刪除曲目，所有修改會立即寫入 `playlist.py`。
- 完整離線推論：BLIP、MusicGen 皆在本機執行，可在無網路情境透過 Seed + Reflection 鎖定重現作品。

## 2. 系統架構

```
Webcam / 圖片上傳 → OpenCV (CLAHE) → MTCNN 臉部偵測 → FER + CK+ + DeepFace 投票
                                 ↓
                          指數平滑 / 單人或多人模式
                                 ↓
              情緒映射表 + 信心閾值 → SoundCloud 播放器 + 可視化面板

AI 音樂生成實驗室：
圖片 → BLIP 場景敘述 + 情緒摘要 + 視覺特徵
      ↓
      Reflection 模式：Writer → Reviewer → Writer（可鎖定）
      Direct 模式：情緒 + 場景 + 自訂風格直接組合，不呼叫 LLM
      ↓
      MusicGen（Small / Medium）→ 30 秒音訊 → Gradio Audio Player
```

## 3. 功能清單

1. 即時 Webcam 與圖片上傳情緒分析（單人 / 多人）。
2. 聲音冷卻與靜音提示，確保歌曲不被頻繁打斷。
3. Seed 隨機預設＋鎖定模式，允許在 Demo 中快速切換或完全重現結果。
4. Reflection 控制：
   - **啟用**：Writer / Reviewer 反思三段式提示。
   - **鎖定**：固定上一次 LLM 回應，僅換 Seed 產生不同音樂。
   - **停用**：完全不呼叫 LLM，直接用情緒摘要 + 場景 + 自訂風格組合指令。
5. Playlist 管理：解析 SoundCloud Embed、檢視每個情緒清單、刪除曲目，並自動重載 `playlist.py`。
6. JSON 風格序列化：任何清單更新都會以 deterministic 格式覆寫 `playlist.py`，方便版本控制。

## 4. 技術棧

| 模組 | 技術 |
| --- | --- |
| 臉部與情緒辨識 | `OpenCV`, `fer`, `mtcnn`, `deepface`, CLAHE 增強 |
| 視覺化與 UI | `Gradio Blocks`, `Plotly`, `Matplotlib` |
| AI 生成 | `transformers` (BLIP, MusicGen), `torch`, Groq SDK, Google Generative AI |
| 音樂播放 | SoundCloud iframe + 自訂播放清單 |
| 其他 | `dotenv`, `numpy`, `pandas`-free設計（使用 `gr.Dataframe` 顯示） |

## 5. 安裝與執行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 第一次執行會自動下載 BLIP (~1 GB) 與 MusicGen (~3 GB) 權重。

# 建立環境設定檔並填入金鑰
Copy-Item .env.example .env
notepad .env

# （或）直接在目前 PowerShell 工作階段設定暫時性的環境變數
# 設定 API 金鑰（AI 音樂生成實驗室需要）
$env:GROQ_API_KEY="你的 Groq 金鑰"
$env:GEMINI_API_KEY="你的 Gemini 金鑰"  # 若僅使用 Groq 可省略

python main.py          # http://127.0.0.1:7860
python main.py --share   # 取得 72 小時有效的公開連結
```

資料夾結構：

```
emoji_dj/
├─ main.py             # Gradio Blocks 主程式（整合入口）
├─ settings.py         # 全域設定與常數
├─ playlist_utils.py   # 播放清單管理邏輯
├─ emotion_pipeline.py # 情緒偵測與影像處理
├─ music_lab.py        # AI 音樂生成實驗室邏輯
├─ playlist.py         # 情緒對應播放清單資料（自動生成）
├─ requirements.txt
└─ README.md
```

## 6. AI 音樂生成實驗室詳解

### 6.1 模式與控制

- **Seed**：預設顯示隨機值；鎖定後可重現相同音訊。
- **Reflection**：
  1. 啟用 + 鎖定：Writer/Reviewer 整段文字固定，僅 Seed 影響音樂。
  2. 啟用 + 不鎖定：每次重新對話，適合探索更多敘事。
  3. 停用：完全不呼叫 LLM，音樂提示由情緒摘要、場景描述、自訂風格與情緒強化提示組成，適合無網路模式。
- **LLM 選擇**：Gemini 2.5 Flash 預設；可改用 Groq GPT-OSS-120B、Llama 3.1 8B 等。
- **MusicGen 模型**：Small(1.5B) 速度快；Medium(3.3B) 層次佳。

### 6.2 Reflection 流程

1. Writer 依情緒 / 場景 / 視覺屬性寫出富有結構的提示（Summary、Tempo、Key/Mode、Main Motif 等）。
2. Reviewer 逐項挑錯並提出可執行修改。
3. Writer 依指令重寫最終提示。
4. Reflection 鎖定後重複使用該三段結果；停用時以 deterministic 指示直接輸入 MusicGen。

### 6.3 Direct Prompt 範本

```
[Direct Music Prompt · 無 LLM 模式]
情緒摘要：...
場景描述：...
自訂風格：...
情緒強化提示：...
請依上述資訊設定節奏、調性、主要樂器、配器層次與混音空間。
```

## 7. 播放清單管理

- 將 SoundCloud 分享的 iframe embed 貼上即可解析出曲目標題與 Track/Playlist ID。
- 可選情緒分類新增曲目，系統自動寫入 `playlist.py` 並重載。
- 右側面板能瀏覽各情緒清單、利用資料表或 Markdown 檢視曲目，再從下拉選單刪除指定 Track ID。
- 所有變更立即反映在介面與情緒播放器中。

## 8. 情緒對應音樂

| 情緒 | 門檻（預設 55%） | 代表曲目 | 備註 |
| --- | --- | --- | --- |
| happy | 可下修 | [AShamaluevMusic - Motion](https://soundcloud.com/ashamaluevmusic/motion) 等 | 流行/電音 |
| sad | 可下修 | [Shiloh Dynasty - Novocaine](https://soundcloud.com/shilohsdynasty/novocaine) 等 | 情緒鋼琴 / LoFi |
| angry | 可下修 | [RoyaltyFreeMetalInstrumentals - Impulse](https://soundcloud.com/jacob-lizotte-315643634/impulse-royalty-free-heavy-metal-instrumental-creative-commons-download) 等 | 工業 / 金屬 |
| fear | 可下修 | [MintWhale - Mystical Forest](https://soundcloud.com/mintwhalemusic/mystical-forest-by-mintwhale) 等 | 暗黑氛圍 |
| surprise | 可下修 | [Lowtone Music - Funk Jazz](https://soundcloud.com/lowtone_music/funk-jazz-groovy-funk-music-free-download) | Funk / Jazz |
| neutral | 門檻以下或無臉 | [Chillhop Music - Fall 2020](https://soundcloud.com/chillhopdotcom/chillhop-essentials-fall-2020-chill-instrumental-beats) 等 | LoFi / Cafe |

每次情緒切換時會從該情緒的播放池中隨機挑曲；若冷卻尚未結束則維持上一首並提示剩餘時間。

## 9. 操作小技巧

1. 攝影機畫面保持穩定 1~2 秒，可讓指數平滑聚焦主要情緒。
2. 「情緒敏感度門檻」可在 0.30~0.80 調整；活動場合建議 0.45 左右以提高切歌頻率。
3. 「最短播放秒數」預設 20 秒，可依場地噪音調整。
4. 若偵測畫面過暗，可補光或使用內建 CLAHE；DeepFace 未載入時系統會自動退回 FER/CK+。
5. 圖片上傳沿用目前的偵測模式與滑桿設定，結果直接輸出在情緒面板與音樂播放器。
6. Seed 列為必填欄位時輸入整數即可固定結果；留空則採預設隨機種子。
7. Playlist tab 內刪除曲目後若需要版本控制，可查看 `git diff playlist.py` 確認變動。

## 10. 疑難排解

- 無法開啟攝影機：確認瀏覽器權限或調低 `WEB_CAM_RESOLUTION`。
- 情緒偵測不到臉：確保畫面亮度，或上傳照片測試；系統會回退到 neutral 播放清單。
- SoundCloud 被防火牆阻擋：可在 `playlist.py` 內改為自有音訊檔網址。
- MusicGen 生成過慢：改用 Small 模型並縮短 Seed 鎖定區間；CPU 模式下建議預留 30 秒。
- BLIP 權重下載失敗：清除 `~/.cache/huggingface` 後重新啟動。
- Groq/Gemini Rate Limit：介面會顯示 429 警告，稍候再試或切換模型。

## 11. 後續延伸

1. 加入翻譯模型（如 NLLB）將使用者描述轉成英文，以提升 MusicGen 理解度。
2. 針對生成音樂導入自動品質評估（audio-classification）。
3. 將情緒歷史輸出為 MIDI 或 Ableton Live Set，協助進一步製作。
4. 串接 CLIP/Vision Transformer 進行風格分類並回饋給提示詞。

此 README 為最終提交版本，概述所有目前已實作的功能。如需了解更多實作細節，請直接閱讀 `main.py` 或進一步查閱專案議題紀錄。
