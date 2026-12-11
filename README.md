# whisper2voice-listen：WhisperVC 中文耳語轉正常語音，推論重建與試聽

**試聽頁：** https://kelvin820.github.io/whisper2voice-listen/

[WhisperVC](https://arxiv.org/abs/2511.01056)（Liu & Li，Interspeech 2026）公開了中文、英文權重，但沒有公開推論程式碼。
這個倉庫依照權重檔裡的參數名稱和形狀，加上論文 v2 的描述，把推論流程重建出來，
再用作者官方試聽頁的中文範例對照，確認接法正確。

## 推論流程（以權重為準）

```
耳語 16 kHz
 → Whisper-large-v3 編碼器（637M）→ adapter（Linear-ReLU-Linear，殘差相加）
 → InstanceNorm → VAE 對齊器 D(E_w(C))（Conformer 4+4 個 block，d=512）
 → 線性插值到 mel 長度 → Conv1d 投影到 256 維（加上 256 維說話者 embedding）
 → FastSpeech2 解碼器（6 層）→ 粗 mel M_c
 → 殘差流匹配（Matcha-TTS 架構的 U-Net）→ M = M_c + R
 → HiFi-GAN V1（22.05 kHz，hop 256）
```

說話者 embedding 用 WeSpeaker SimAM-ResNet34（VoxBlink2 預訓練，再用 VoxCeleb2 微調）。

## 驗證結果

拿官方試聽頁的 15 組中文範例，比較重建版粗 mel 和官方輸出的 mel（扣掉整體音量後算 L1）：

| 版本 | L1 |
|---|---|
| 最初的猜測 | 1.414 |
| 搜尋後的最佳接法（`search.py`） | **0.441** |
| 參考：聲碼器把官方輸出重新合成一次的誤差下限 | 約 0.34 |
| 參考：不走 VAE 對齊器 | 0.886 |

還沒解決的地方：
- 流匹配（CFM）的接法還沒完全對上：溫度 0.3 時只略優於粗 mel，溫度 1.0 時反而變差。
- gate（判斷是不是耳語的分類器）的用法不確定，推論時固定走耳語路徑。

## 使用方式

```powershell
python -m venv .venv
.venv\Scripts\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install safetensors soundfile librosa numpy scipy huggingface_hub
# 權重：先在 https://huggingface.co/RaydonLiu/WhisperVC 同意使用條款，再執行 hf auth login
hf download RaydonLiu/WhisperVC whispervc_cn_v1.safetensors --local-dir weights
hf download gaunernst/wespeaker-voxblink2-samresnet34-ft --local-dir weights/wespeaker_samresnet34_ft
.venv\Scripts\python wvc\convert.py --spk 正常聲參考.wav --out out 耳語.wav
```

只用 CPU（i7-8665U）時，一句約 25–35 秒，大部分時間花在 Whisper 編碼器。

## 授權

- WhisperVC 權重：CC BY-NC-SA 4.0，**不包含在本倉庫**，請自行到 Hugging Face 下載。
- 試聽音檔：耳語、正常聲和官方輸出來自 [WhisperVC 官方試聽頁](https://demo-whispervc.github.io/demo-whispervc/)
  （AISHELL6-Whisper，CC BY-NC-SA 4.0）。重建版輸出是用上述權重產生的，同樣以 CC BY-NC-SA 4.0 提供，限非商業用途。
- `wvc/spk.py` 改寫自 [wenet-e2e/wespeaker](https://github.com/wenet-e2e/wespeaker)（Apache-2.0）。
  模型結構參考 openai-whisper、ming024/FastSpeech2、Matcha-TTS、jik876/hifi-gan。
