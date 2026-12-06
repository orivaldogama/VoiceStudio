# MuseTalk Lip-Sync Implementation Tasks

## Phase 1: Foundation (Backend Services)

### Task 1.1: Model Download & Setup
- [ ] Add MuseTalk model download to `scripts/setup_models.py` (or create new setup script)
- [ ] Hash-pin all 4 model files (musetalk.pth, vae.pth, dwpose.pth, face-parse-bisenet.pth)
- [ ] Add to first-run setup flow (Settings → Engines → MuseTalk)
- [ ] Verify downloads work behind GFW (mirror to GitHub Releases)

### Task 1.2: Core Service (`backend/services/musetalk_lipsync.py`)
- [ ] `MuseTalkLipSync` class with lazy model loading
- [ ] `load_models()` — thread-safe singleton initialization
- [ ] `extract_reference_frame(video_path)` → (frame_bgr, frame_idx)
- [ ] `preprocess_audio(audio_path)` → float32 array @ 16kHz mono
- [ ] `infer(ref_frame, audio)` → List[256×256 BGR frames]
- [ ] `paste_back(original_video, frames, ref_idx, output_path)`
- [ ] Device management (CUDA/MPS/CPU) with fallback chain
- [ ] FP16 inference by default, FP32 fallback
- [ ] VRAM monitoring + OOM recovery (clear cache, retry smaller batch)

### Task 1.3: Cache & Utilities
- [ ] `compute_lipsync_cache_key(job, lang_code)` — video_hash + audio_hash + model_ver
- [ ] `find_cached_lipsync(job, lang_code)` — check disk + validate hashes
- [ ] `save_lipsync_artifact(job_id, lang_code, output_path, metadata)`
- [ ] Model version tracking (`musetalk-1.0`)

### Task 1.4: Unit Tests (`tests/test_musetalk_*.py`)
- [ ] Test model loading with hash verification
- [ ] Test reference frame extraction (various aspect ratios, face positions)
- [ ] Test audio preprocessing (stereo→mono, resample, duration match)
- [ ] Test cache key generation & invalidation
- [ ] Test error cases: no face, audio too short, corrupt video

---

## Phase 2: Pipeline Integration

### Task 2.1: Job Schema Extensions (`backend/services/dub_pipeline.py`)
- [ ] Add `lipsync` dict to job schema
- [ ] Per-language status: pending/processing/done/failed
- [ ] Metadata fields: video_path, model_version, hashes, timestamps
- [ ] Migration helper for existing jobs (add empty `lipsync` dict)

### Task 2.2: API Router (`backend/api/routers/dub_lipsync.py` — NEW FILE)
- [ ] `POST /dub/lipsync/{job_id}` — start lip-sync generation
  - Body: `{language_code: str, force_regenerate?: bool}`
  - Returns: `{task_id: str}` for SSE streaming
- [ ] `GET /dub/lipsync/{job_id}/{lang_code}/stream` — SSE progress
  - Events: `progress` (0-100), `stage` (extract/preprocess/infer/paste/done), `error`
- [ ] `GET /dub/lipsync-status/{job_id}` — list all tracks' lip-sync status
- [ ] `DELETE /dub/lipsync/{job_id}/{lang_code}` — clear cache, reset status

### Task 2.3: Background Task Integration
- [ ] Register lip-sync task with `task_manager`
- [ ] Implement abort support (check `job.get("aborted")`)
- [ ] Progress reporting via `task_manager` events
- [ ] Structured failure reporting (reuse `core.failure.build_failure`)

### Task 2.4: Integration Tests
- [ ] Full pipeline: upload → transcribe → translate → TTS → lip-sync → export
- [ ] Multi-language lip-sync (generate EN + ES, lip-sync both)
- [ ] Cache hit: second run with same inputs completes instantly
- [ ] Cache miss: change translation → lip-sync regenerates
- [ ] Abort mid-generation cleans up partial output

---

## Phase 3: Export & Frontend

### Task 3.1: Export Integration (`backend/api/routers/dub_export.py`)
- [ ] Modify `dub_download` to prefer lip-synced video for default track
- [ ] Fallback chain: lip-synced → smart_fit retimed → original
- [ ] Pass lip-synced video through existing retime/burn-subs pipeline
- [ ] Update `video_retime.py` to handle lip-synced source (already CFR)

### Task 3.2: Frontend Types & State
- [ ] Add `LipSyncStatus` type to `electron/src/renderer/src/features/dub/dub-session.ts`
- [ ] Add `lipsync` field to `DubSession` / `DubTrack` types
- [ ] API client methods in `electron/src/renderer/src/api/dub.ts`

### Task 3.3: Export Panel (`dub-export-panel.tsx`)
- [ ] Per-track "Video lip-sync" section (show when track exists)
- [ ] Status badge: Not generated | Generating… | Ready | Failed
- [ ] "Generate" button → calls API → shows SSE progress modal
- [ ] "Clear cache" button (appears when Ready)
- [ ] Disabled during export

### Task 3.4: Generation Review (`dub-generation-review.tsx`)
- [ ] Show lip-sync status per language in review table
- [ ] Preview button for lip-synced segment (like speech preview)

### Task 3.5: Timing Panel Update (`dub-timing-panel.tsx`)
- [ ] Rename `strict_slot` label: "Audio lip-sync" (was "Lip sync")
- [ ] Add info tip: "Aligns audio duration only; for visual lip-sync use Video lip-sync in Export"
- [ ] Keep `strict_slot` as default for backward compatibility

### Task 3.6: Localization (21 locales)
- [ ] Add keys to all `electron/src/renderer/src/i18n/locales/*.json`:
  - `dub.lip_sync_video` — "Video lip-sync"
  - `dub.lip_sync_video_hint` — "Generate a new video where mouth movements match the dubbed audio"
  - `dub.lip_sync_status_not_generated` — "Not generated"
  - `dub.lip_sync_status_generating` — "Generating…"
  - `dub.lip_sync_status_ready` — "Ready"
  - `dub.lip_sync_status_failed` — "Failed"
  - `dub.lip_sync_generate` — "Generate lip-sync"
  - `dub.lip_sync_clear` — "Clear cache"
  - `export.lip_sync_video` — "Use video lip-sync"
  - `export.lip_sync_video_hint` — "Export the lip-synced video instead of the original"

---

## Phase 4: Optimization & Polish

### Task 4.1: Performance Optimization
- [ ] Batched inference (configurable batch size based on VRAM)
- [ ] Multi-GPU data parallel (split frames across GPUs)
- [ ] ONNX Runtime export for CPU fallback
- [ ] INT8 quantization option (environment variable)
- [ ] Frame-level temporal smoothing (reduce flicker)

### Task 4.2: Quality Improvements
- [ ] Better face tracking (optical flow between frames)
- [ ] Improved mouth mask (BiSeNet + temporal consistency)
- [ ] Poisson blending for seamless paste-back
- [ ] Eye blink preservation (don't freeze eye region)

### Task 4.3: E2E Tests (Playwright)
- [ ] `tests/e2e/lipsync.spec.ts` — full user flow
- [ ] Test: Generate dub → Video lip-sync → Export → Verify playback
- [ ] Test: Lip-sync fails (no face) → Shows error → Export still works
- [ ] Test: Multi-language lip-sync → Export each track

### Task 4.4: Documentation
- [ ] Update `docs/electron-dubbing.md` with lip-sync section
- [ ] Add hardware requirements to README
- [ ] Create troubleshooting guide (OOM, no face, sync drift)

---

## Agent Assignment

| Agent | Tasks | Focus |
|-------|-------|-------|
| **backend-architect** | 1.1, 1.2, 1.3, 2.1, 2.2, 2.3 | Core service, API, job schema |
| **ml-engineer** | 1.2 (inference), 4.1, 4.2 | MuseTalk model integration, optimization |
| **frontend-engineer** | 3.2, 3.3, 3.4, 3.5, 3.6 | UI components, state, localization |
| **test-engineer** | 1.4, 2.4, 4.3 | Unit, integration, E2E tests |
| **devops-engineer** | 1.1, 4.1 (ONNX), model hosting | Model download, CI/CD, quantization |

---

## Dependencies Between Tasks

```
1.1 → 1.2 → 1.3 → 1.4
           ↓
2.1 → 2.2 → 2.3 → 2.4
           ↓
3.1 → 3.2 → 3.3, 3.4, 3.5, 3.6 (parallel)
           ↓
4.1, 4.2, 4.3, 4.4 (parallel, after 3.x done)
```

---

## Definition of Done per Phase

**Phase 1**: `python -m pytest tests/test_musetalk_*.py -v` passes; model loads on CUDA/MPS/CPU

**Phase 2**: `POST /dub/lipsync/{id}` returns task_id; SSE streams progress; completes with video file on disk

**Phase 3**: Export panel shows lip-sync controls; clicking Generate shows progress; exported video uses lip-synced source

**Phase 4**: E2E test passes; 5-min video lip-syncs in <10 min on RTX 3080; all 21 locales have strings

---

## Risk Mitigation Checklist

- [ ] MuseTalk license verified (Apache-2.0) — no GPL contamination
- [ ] Model files mirrored to GitHub Releases (GFW resilience)
- [ ] VRAM OOM handled gracefully (clear cache, retry FP16, fallback CPU)
- [ ] No-face detection → structured error → export falls back to original
- [ ] Audio/video sync validated post-paste (ASR QC on output)
- [ ] Synthetic watermark applied to lip-synced video output