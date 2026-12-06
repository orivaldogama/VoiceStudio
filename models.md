# VoiceStudio — Catálogo de Modelos

Total de modelos disponíveis: **48**

Os modelos são organizados pelos níveis de performance do VoiceStudio: **Rápido**, **Equilibrado**, **Qualidade** e **Máximo**.

---

## 🎯 Modelos por Nível de Performance

### Rápido

| Modelo | Função | Tamanho |
|--------|--------|---------|
| `k2-fsa/OmniVoice` | TTS (voz) | 2.4 GB |
| `Systran/faster-whisper-base` | ASR (transcrição) | 0.15 GB |
| `csukuangfj/sherpa-onnx-whisper-tiny` | ASR (transcrição) | 0.104 GB |

### Equilibrado

| Modelo | Função | Tamanho |
|--------|--------|---------|
| `k2-fsa/OmniVoice` | TTS (voz) | 2.4 GB |
| `deepdml/faster-whisper-large-v3-turbo-ct2` | ASR (transcrição) | 1.6 GB |
| `csukuangfj/sherpa-onnx-whisper-tiny` | ASR (transcrição) | 0.104 GB |
| `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | ASR (transcrição) | 0.67 GB |

### Qualidade

| Modelo | Função | Tamanho |
|--------|--------|---------|
| `k2-fsa/OmniVoice` | TTS (voz) | 2.4 GB |
| `Systran/faster-whisper-large-v3` | ASR (transcrição) | 2.9 GB |
| `csukuangfj/sherpa-onnx-whisper-tiny` | ASR (transcrição) | 0.104 GB |
| `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | ASR (transcrição) | 0.67 GB |
| `facebook/nllb-200-distilled-600M` | Tradução | 2.4 GB |

### Máximo

| Modelo | Função | Tamanho |
|--------|--------|---------|
| `k2-fsa/OmniVoice` | TTS (voz) | 2.4 GB |
| `Systran/faster-whisper-large-v3` | ASR (transcrição) | 2.9 GB |
| `csukuangfj/sherpa-onnx-whisper-tiny` | ASR (transcrição) | 0.104 GB |
| `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | ASR (transcrição) | 0.67 GB |
| `facebook/nllb-200-distilled-600M` | Tradução | 2.4 GB |

---

## 📦 Todos os Modelos por Categoria

### ASR — Transcrição (23 modelos)

| Modelo | Tamanho | Motores | Notas |
|--------|---------|---------|-------|
| `csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23` | 0.025 GB | sherpa-onnx-asr | Tiny Chinese streaming model, very low latency. CPU. Requires sherpa-onnx. |
| `csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17` | 0.044 GB | sherpa-onnx-asr | Tiny English streaming model, very low latency. CPU. Requires sherpa-onnx. |
| `UsefulSensors/moonshine-tiny` | 0.05 GB | moonshine | Smallest/fastest Moonshine, sub-200ms latency. Lower accuracy than base. Require |
| `mlx-community/whisper-tiny-mlx` | 0.08 GB | mlx-whisper |  |
| `csukuangfj/sherpa-onnx-whisper-tiny` | 0.104 GB | sherpa-onnx-asr | Recommended cross-platform dictation default (auto-detect). CPU, int8 ONNX. Requ |
| `UsefulSensors/moonshine-base` | 0.12 GB | moonshine | Variable-length processing, sub-200ms latency. Great for CPU/edge. Requires moon |
| `Systran/faster-whisper-base` | 0.15 GB | faster-whisper, faster-whisper-isolated, whisperx | Lowest accuracy but near-instant. Good for rapid iteration. |
| `csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20` | 0.2 GB | sherpa-onnx-asr | True streaming partials as you speak (zh+en). CPU. Requires sherpa-onnx. |
| `csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en` | 0.24 GB | sherpa-onnx-asr | True streaming partials (zh+en). CPU. Requires sherpa-onnx. |
| `Systran/faster-whisper-small` | 0.5 GB | faster-whisper, faster-whisper-isolated, whisperx | Quick previews and testing. ~2× faster than medium. The light pick on CPU-only m |
| `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` | 0.66 GB | sherpa-onnx-asr | English live dictation. CPU, int8 ONNX. Requires sherpa-onnx. |
| `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | 0.67 GB | sherpa-onnx-asr | Multilingual European-language dictation. CPU, int8 ONNX. Requires sherpa-onnx. |
| `nvidia/parakeet-tdt-0.6b-v3` | 1.2 GB | nemo-parakeet | Beats Whisper large-v3 on English benchmarks. Requires nemo_toolkit[asr]. |
| `nvidia/parakeet-tdt-0.6b-v2` | 1.2 GB | nemo-parakeet | English-optimized with punctuation/capitalization. Requires nemo_toolkit[asr]. |
| `mlx-community/parakeet-tdt-0.6b-v3` | 1.2 GB | parakeet-mlx | The Parakeet tier for Apple Silicon: 25 European languages, TDT word timestamps, |
| `Systran/faster-distil-whisper-large-v3` | 1.5 GB | faster-whisper, faster-whisper-isolated, whisperx | Knowledge-distilled from large-v3. Good accuracy at higher speed. |
| `Systran/faster-whisper-medium` | 1.5 GB | faster-whisper, faster-whisper-isolated, whisperx | Good balance of speed and accuracy. Half the VRAM of large-v3. |
| `mlx-community/whisper-large-v3-turbo` | 1.6 GB | mlx-whisper | 5× faster than large-v3, 0.8B params. Best for live dictation on Apple Silicon. |
| `openai/whisper-large-v3-turbo` | 1.6 GB | pytorch-whisper | Smaller PyTorch build for AMD GPUs whose VRAM cannot hold large-v3; dictation pi |
| `deepdml/faster-whisper-large-v3-turbo-ct2` | 1.6 GB | faster-whisper, faster-whisper-isolated, whisperx | Best speed/quality tradeoff. 5× faster than large-v3 with minimal WER loss. Comm |
| `Systran/faster-whisper-large-v3` | 2.9 GB | faster-whisper, faster-whisper-isolated, whisperx | The universal pick: best word-timestamp robustness for dubbing, runs on CUDA and |
| `mlx-community/whisper-large-v3-mlx` | 3.0 GB | mlx-whisper | Metal-accelerated on Apple Silicon — the curated dubbing/transcription pick on t |
| `openai/whisper-large-v3` | 3.1 GB | pytorch-whisper | CTranslate2 has no ROCm backend, so on AMD GPUs this PyTorch build is the accele |

### TTS — Síntese de Voz (21 modelos)

| Modelo | Tamanho | Motores | Notas |
|--------|---------|---------|-------|
| `KittenML/kitten-tts-mini-0.8` | 0.08 GB | kittentts |  |
| `mlx-community/Kokoro-82M-bf16` | 0.15 GB | mlx-audio | Apple Silicon only — via mlx-audio backend. |
| `mlx-community/MeloTTS-English-v3-MLX` | 0.2 GB | mlx-audio | Apple Silicon only — via mlx-audio backend. |
| `OpenMOSS-Team/MOSS-TTS-Nano-100M` | 0.4 GB | moss-tts-nano |  |
| `mlx-community/Chatterbox-TTS-4bit` | 0.5 GB | mlx-audio | Apple Silicon only — via mlx-audio backend. |
| `mlx-community/Llama-OuteTTS-1.0-1B-4bit` | 0.8 GB | mlx-audio | Apple Silicon only — via mlx-audio backend. |
| `Lourdle/Fun-CosyVoice3-0.5B-2512-GGUF` | 0.9 GB | cosyvoice-gguf | Optional, pinned community GGUF port. Q4_K_M can sound muffled; review the upstr |
| `mlx-community/csm-1b-8bit` | 1.1 GB | mlx-audio | Apple Silicon only — via mlx-audio backend. |
| `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit` | 1.4 GB | mlx-audio | Apple Silicon only — via mlx-audio backend. |
| `mlx-community/whisper-large-v3-turbo-asr-fp16` | 1.6 GB | mlx-audio | Apple Silicon only — OuteTTS reads the reference clip with it. |
| `lj1995/GPT-SoVITS` | 2.0 GB | gpt-sovits |  |
| `mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit` | 2.0 GB | mlx-audio | Apple Silicon only. Clones a saved voice from its reference audio and transcript |
| `k2-fsa/OmniVoice` | 2.4 GB | omnivoice, omnivoice-subprocess |  |
| `inclusionAI/Ming-3.0-tts-0.5b` | 2.8 GB | ming-tts | Optional opt-in engine (own venv, NVIDIA CUDA only). MIT per the model card; rev |
| `audio-cpp/audio.cpp-gguf` | 2.96 GB | audiocpp-dots | dots.tts on the native audio.cpp runtime, including Windows. Apache-2.0 weights. |
| `mlx-community/Dia-1.6B` | 3.2 GB | mlx-audio | Apple Silicon only — via mlx-audio backend. |
| `mlx-community/VoxCPM2-8bit` | 3.3 GB | mlx-audio | Apple Silicon only — via mlx-audio backend. Speaks the text as written; voice cl |
| `audio-cpp/audio.cpp-gguf` | 4.98 GB | audiocpp | Optional audio.cpp bundle for native voice cloning and up-to-four-speaker diaris |
| `openbmb/VoxCPM2` | 5.0 GB | voxcpm2 |  |
| `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | 5.4 GB | cosyvoice |  |
| `Jmica/Drama-3-GGUF` | 18.93 GB | audiocpp-drama3 | Built with Fish Audio. Fish Audio Drama 3 (35B-A3B MoE) Q3_K_S GGUF on the nativ |

### Tradução (1 modelos)

| Modelo | Tamanho | Motores | Notas |
|--------|---------|---------|-------|
| `facebook/nllb-200-distilled-600M` | 2.4 GB | — | Best fully-local translation quality. Install explicitly before selecting NLLB;  |

### Diarização (1 modelos)

| Modelo | Tamanho | Motores | Notas |
|--------|---------|---------|-------|
| `pyannote/speaker-diarization-3.1` | 0.8 GB | — | Requires access to both pyannote repositories and an HF token. |

### Efeitos Sonoros (1 modelos)

| Modelo | Tamanho | Motores | Notas |
|--------|---------|---------|-------|
| `OpenMOSS-Team/MOSS-SoundEffect-v2.0` | 10.5 GB | — | Installed from Tools > Sound effects. NVIDIA GPU only. Apache-2.0. |

### Lip-sync de Vídeo (1 modelos)

| Modelo | Tamanho | Motores | Notas |
|--------|---------|---------|-------|
| `TMElyralab/MuseTalk` | 5.5 GB | — | Installed on demand from Dubbing > Export > Video lip-sync. NVIDIA GPU recommend |

