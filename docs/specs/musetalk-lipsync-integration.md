# MuseTalk Lip-Sync Integration Plan

## Executive Summary

Add **true visual lip-sync** to VoiceStudio's video dubbing pipeline using the **MuseTalk** model. Current "lip sync" (`strict_slot` timing strategy) only aligns audio duration to subtitle slots — it does **not** modify the video to match mouth movements to the new speech. MuseTalk generates a new video where the speaker's mouth movements match the dubbed audio.

---

## Current Architecture Analysis

### Dubbing Pipeline Flow
```
1. Upload → Ingest (extract audio, scene detection, thumbnail)
2. Transcribe (ASR + forced alignment → word-level timestamps)
3. Translate (segments → target language)
4. TTS Generate (per-segment cloned speech → dubbed track)
5. Mix (dubbed track + separated background bed)
6. Export (mux into video with optional video retime: stretch_video / smart_fit)
```

### Where Lip-Sync Fits
**After step 4 (TTS Generate), before step 6 (Export)**:
- Input: Original video + dubbed audio track (per language)
- Output: Lip-synced video (per language)
- Can be cached per `(job_id, language_code, video_hash)`

### Key Integration Points
| Component | File | Role |
|-----------|------|------|
| Job state | `backend/services/dub_pipeline.py` | In-memory + SQLite job persistence |
| Generation | `backend/api/routers/dub_generate.py` | TTS synthesis, checkpointing, segment cache |
| Export | `backend/api/routers/dub_export.py` | FFmpeg mux, video retime (smart_fit/stretch_video), burn subs |
| Video retime | `backend/services/video_retime.py` | Per-segment video speedup/slowdown |
| Video encoder | `backend/services/video_encoder.py` | HW/SW encoder selection, resolution caps |
| Frontend timing | `electron/src/renderer/src/features/dub/dub-timing-panel.tsx` | `strict_slot` = "Lip sync" (audio only) |

---

## MuseTalk Technical Requirements

### Model Characteristics
- **Repository**: `TMElyralab/MuseTalk` (Hugging Face)
- **License**: Apache-2.0 (commercial-friendly)
- **Input**: Reference video (or image) + audio (16 kHz mono)
- **Output**: 256×256 video at 25 fps, lip-synced to audio
- **Models**: `musetalk.pth`, `vae.pth`, `dwpose.pth`, `face-parse-bisenet.pth`
- **Dependencies**: PyTorch, OpenCV, face-alignment, insightface, diffusers
- **VRAM**: ~6–8 GB for 256×256 inference
- **Speed**: ~0.5–1.5× realtime on RTX 3080/4090

### Processing Pipeline
```
Reference Video → Face Detection + Alignment → Latent Encoding
                                                              ↓
Dubbed Audio → Whisper Features → MuseTalk Diffusion → Decoded Frames → 256×256 Video
                                                              ↓
                                    Post-process → Paste back to original resolution
```

---

## Integration Design

### 1. New Service: `backend/services/musetalk_lipsync.py`

```python
# Core responsibilities:
# - Model loading/lazy initialization (singleton per process)
# - Reference frame extraction (first frame with clear face)
# - Audio preprocessing (resample to 16 kHz mono)
# - Inference (batched for long videos)
# - Post-processing: paste generated mouth region back to original frame
# - Cache management (keyed by video_hash + audio_hash + model_version)
```

### 2. Job Data Extensions (`dub_pipeline.py`)

Add to job dict:
```python
"lipsync": {
    "<lang_code>": {
        "status": "pending|processing|done|failed",
        "video_path": "dubbed_lipsync_<lang>.mp4",
        "model_version": "musetalk-1.0",
        "reference_frame": 0,      # frame index used as reference
        "source_video_hash": "sha256...",
        "audio_hash": "sha256...",
        "created_at": 1234567890.0,
        "error": null
    }
}
```

### 3. API Endpoints (`dub_export.py` or new `dub_lipsync.py`)

| Endpoint | Purpose |
|----------|---------|
| `POST /dub/lipsync/{job_id}` | Start lip-sync generation for a dubbed track |
| `GET /dub/lipsync/{job_id}/{lang}` | Stream progress (SSE) |
| `GET /dub/lipsync-status/{job_id}` | List lip-sync status per language |

### 4. Export Integration

When lip-synced video exists for the default track:
- Use lip-synced video as source for mux instead of original
- Still apply smart_fit/stretch_video retime if needed (on lip-synced video)
- Burn subtitles on lip-synced video
- Fall back to original video if lip-sync failed or not generated

---

## Implementation Phases

### Phase 1: Foundation (Week 1)
- [ ] Add MuseTalk model download to first-run setup (hash-pinned)
- [ ] Create `musetalk_lipsync.py` service with model loader
- [ ] Implement reference frame extraction (face detection + alignment)
- [ ] Implement audio preprocessing pipeline
- [ ] Basic inference loop (single clip)
- [ ] Unit tests with synthetic data

### Phase 2: Pipeline Integration (Week 2)
- [ ] Add lip-sync state to job schema (`dub_pipeline.py`)
- [ ] Implement `POST /dub/lipsync/{job_id}` endpoint
- [ ] SSE progress streaming (per-batch or per-second)
- [ ] Cache invalidation (video_hash + audio_hash + model_version)
- [ ] Error handling + structured failure reporting
- [ ] Integration test: full dub → lip-sync → export

### Phase 3: Export & Frontend (Week 3)
- [ ] Modify `dub_export.py` to prefer lip-synced video
- [ ] Add lip-sync toggle to Export panel (per track)
- [ ] Add lip-sync status to Dub page (generation review)
- [ ] Localization strings for 21 languages
- [ ] Update timing panel: rename `strict_slot` → "Audio lip-sync", add "Video lip-sync" option

### Phase 4: Optimization (Week 4)
- [ ] Batched inference for long videos (reduce VRAM spikes)
- [ ] Multi-GPU support (data parallel across GPUs)
- [ ] CPU fallback (ONNX Runtime) for users without GPU
- [ ] Model quantization (FP16/INT8) for faster inference
- [ ] Benchmark & document hardware requirements

---

## Detailed Technical Spec

### Model Loading
```python
# backend/services/musetalk_lipsync.py
from __future__ import annotations
import os
import torch
import cv2
import numpy as np
from pathlib import Path
from functools import lru_cache

MODEL_DIR = Path(os.environ.get("MUSETALK_MODEL_DIR", "models/musetalk"))
MODEL_FILES = {
    "musetalk": "musetalk.pth",
    "vae": "vae.pth",
    "dwpose": "dwpose.pth",
    "face_parse": "face-parse-bisenet.pth",
}
MODEL_URLS = {
    "musetalk": "https://huggingface.co/TMElyralab/MuseTalk/resolve/main/musetalk.pth",
    "vae": "https://huggingface.co/TMElyralab/MuseTalk/resolve/main/vae.pth",
    "dwpose": "https://huggingface.co/TMElyralab/MuseTalk/resolve/main/dwpose.pth",
    "face_parse": "https://huggingface.co/TMElyralab/MuseTalk/resolve/main/face-parse-bisenet.pth",
}
MODEL_SHA256 = {
    "musetalk": "...",  # Pin exact hashes
    "vae": "...",
    "dwpose": "...",
    "face_parse": "...",
}

class MuseTalkLipSync:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self._models = {}
        self._face_detector = None
        self._face_aligner = None
    
    def load_models(self) -> None:
        """Lazy load all models. Thread-safe via module-level lock."""
        # Download if missing (with hash verification)
        # Load each model to self.device
        pass
    
    def extract_reference_frame(self, video_path: str) -> tuple[np.ndarray, int]:
        """Return (reference_frame_bgr, frame_index) of first clear face."""
        # Use ffprobe to get frame count
        # Sample frames (every 30th) → face detection → pick largest face
        pass
    
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """Load audio, resample to 16kHz mono, return float32 array."""
        pass
    
    def infer(self, ref_frame: np.ndarray, audio: np.ndarray) -> list[np.ndarray]:
        """Run MuseTalk inference. Returns list of 256×256 BGR frames."""
        pass
    
    def paste_back(self, original_video: str, generated_frames: list[np.ndarray], 
                   ref_frame_idx: int, output_path: str) -> None:
        """Paste generated mouth region back to original resolution video."""
        pass
```

### Cache Key Strategy
```python
def lipsync_cache_key(job_id: str, lang_code: str, job: dict) -> str:
    video_hash = compute_file_hash(job["video_path"])
    audio_hash = compute_file_hash(job["dubbed_tracks"][lang_code]["path"])
    model_ver = "musetalk-1.0"
    return f"lipsync_{job_id}_{lang_code}_{video_hash[:16]}_{audio_hash[:16]}_{model_ver}"
```

### FFmpeg Post-Processing (Paste Back)
```bash
# 1. Upscale generated 256×256 to original resolution
# 2. Create mouth mask (from face parsing)
# 3. Blend: original * (1-mask) + generated * mask
# 4. Temporal smoothing (optical flow or simple blend)
```

---

## Frontend Changes

### Timing Panel (`dub-timing-panel.tsx`)
```tsx
const MODES: [Strategy, Icon][] = [
  ['strict_slot', SpeechIcon],      // "Audio lip-sync" (current behavior)
  ['concise', TimerIcon],           // Natural timing
  ['smart_fit', WandSparklesIcon],  // Smart Fit (video retime)
  ['stretch_video', StretchHorizontalIcon], // Stretch video
  // NEW: Video lip-sync is a POST-GENERATION step, not a timing strategy
];
```

### Export Panel (`dub-export-panel.tsx`)
- Add "Video lip-sync" checkbox per track (enabled when dubbed track exists)
- Show status: "Not generated" | "Generating..." | "Ready" | "Failed"
- "Generate lip-sync" button triggers `/dub/lipsync/{job_id}`

### Generation Review (`dub-generation-review.tsx`)
- Show lip-sync status per language
- Preview lip-synced video segment (speech preview equivalent)

---

## Hardware Requirements & Fallbacks

| Tier | GPU VRAM | Expected Speed | Fallback |
|------|----------|----------------|----------|
| Recommended | ≥10 GB (RTX 3080/4080/4090) | 0.5–1× realtime | — |
| Minimum | 8 GB (RTX 3070) | 1–2× realtime | FP16 + gradient checkpointing |
| CPU Only | N/A | 10–30× realtime | ONNX Runtime + OpenVINO |
| Apple Silicon | Unified memory | 2–5× realtime | MPS (Metal Performance Shaders) |

### Model Quantization Options
- **FP32** (default): Best quality, highest VRAM
- **FP16**: ~50% VRAM, negligible quality loss
- **INT8**: ~25% VRAM, minor artifacts (use `--quantize int8`)

---

## Security & Compliance

- **No network calls during inference** — models downloaded at setup only
- **Hash-pinned models** — `MODEL_SHA256` verified at download
- **Local-first** — all processing on user's machine
- **Synthetic audio marking** — lip-synced video gets `mark_synthetic` watermark
- **No biometric storage** — reference frame discarded after generation

---

## Testing Strategy

### Unit Tests (`tests/test_musetalk_*.py`)
- Model loading with hash verification
- Reference frame extraction (various video formats)
- Audio preprocessing (resample, mono, duration matching)
- Cache key generation & invalidation
- Error handling (no face detected, audio too short, OOM)

### Integration Tests
- Full pipeline: upload → transcribe → translate → TTS → lip-sync → export
- Multi-language: generate EN + ES dubs → lip-sync both → export both
- Cache hit: re-run lip-sync with same inputs → instant reuse
- Cache miss: change translation → lip-sync regenerates

### E2E Tests (Playwright)
- UI: Generate dub → click "Video lip-sync" → wait for completion → export → verify video plays
- UI: Lip-sync fails gracefully (no face in video) → shows error toast → export still works with original video

---

## Rollout Plan

| Version | Scope |
|---------|-------|
| v1.0 (Alpha) | Opt-in flag `OMNIVOICE_ENABLE_MUSETALK=1`, NVIDIA GPU only, FP32 |
| v1.1 (Beta) | Auto-detect GPU, FP16 default, Apple Silicon MPS support |
| v1.2 (GA) | ONNX CPU fallback, quantization options, multi-GPU, default enabled |

---

## Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| MuseTalk model license changes | Low | High | Apache-2.0 is stable; vendor models locally |
| VRAM OOM on consumer GPUs | Medium | High | FP16 default, batched inference, CPU fallback |
| Face detection fails (side profile, occlusion) | Medium | Medium | Fall back to original video; show warning |
| Audio/video sync drift after paste-back | Medium | High | Temporal smoothing, validate with ASR QC |
| Inference too slow for long videos | Medium | Medium | Batch processing, progress UI, background queue |
| Model download fails (GFW, rate limits) | Low | High | Mirror to GitHub Releases, retry with backoff |

---

## Dependencies to Add

```toml
# pyproject.toml
[project.optional-dependencies]
musetalk = [
    "opencv-python-headless>=4.8",
    "face-alignment>=1.3.5",
    "insightface>=0.7.3",
    "diffusers>=0.21",
    "transformers>=4.35",
    "accelerate>=0.24",
    "onnxruntime-gpu>=1.16; platform_system!='Darwin'",
    "onnxruntime>=1.16; platform_system=='Darwin'",
]
```

---

## Acceptance Criteria

1. **Functional**: User can generate a dub, click "Video lip-sync", get a lip-synced video export
2. **Quality**: Mouth movements visibly match dubbed speech (subjective A/B vs original)
3. **Performance**: ≤2× realtime on RTX 3080 for 5-min video; progress updates every 5s
4. **Reliability**: Failed lip-sync falls back to original video without blocking export
5. **Cache**: Re-running lip-sync with unchanged inputs completes in <1s (cache hit)
6. **Multi-lang**: Can generate lip-sync for multiple languages independently
7. **UI**: All 21 locales have translated strings for lip-sync controls
8. **Tests**: Unit + integration + E2E coverage ≥80% for new code

---

## Appendix: MuseTalk Inference Details

### Input Preparation
```python
# Reference frame: 256×256, aligned face centered
# Audio: 16kHz mono, duration = video duration
# Whisper features: extracted from audio (MuseTalk uses Whisper encoder)
```

### Inference Loop (Pseudocode)
```python
def infer_batched(ref_frame, audio, batch_size=8):
    whisper_feats = extract_whisper_features(audio)  # [T, 384]
    latent_ref = vae_encode(ref_frame)               # [1, 4, 32, 32]
    
    frames = []
    for i in range(0, len(whisper_feats), batch_size):
        batch_feats = whisper_feats[i:i+batch_size]
        noise = torch.randn(batch_size, 4, 32, 32)
        pred_latent = musetalk(unet, noise, batch_feats, latent_ref)
        batch_frames = vae_decode(pred_latent)       # [B, 3, 256, 256]
        frames.extend(batch_frames)
    return frames
```

### Post-Processing (Paste Back)
```python
def paste_back(original_video, generated_256_frames, ref_frame_idx):
    # 1. Detect face in each original frame (or track from ref)
    # 2. Warp generated 256×256 to face bounding box
    # 3. Create mouth mask via face parsing (BiSeNet)
    # 4. Poisson blend or alpha blend mouth region
    # 5. Temporal smoothing (exponential moving average of mask)
    # 6. Write output video with original audio
```

---

*Document version: 1.0*  
*Author: VoiceStudio Team*  
*Date: 2026-12-05*