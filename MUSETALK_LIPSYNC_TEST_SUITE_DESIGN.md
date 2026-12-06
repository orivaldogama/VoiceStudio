# MuseTalk Lip-Sync Integration Test Suite Design

## Architecture Overview

VoiceStudio uses pytest (backend) + Playwright (E2E) + Vitest (frontend) with TDD workflow: write tests first, then implementation. Target: 80%+ coverage for new code.

The MuseTalk lip-sync feature integrates into the existing dub pipeline:
1. **Backend**: New service modules under `backend/services/musetalk/`
2. **API**: New endpoints under `backend/api/routers/dub_lipsync.py`
3. **Frontend**: New components in `electron/src/renderer/src/features/dub/`
4. **E2E**: Playwright tests in `tests/e2e/`

---

## 1. Unit Tests (`backend/tests/test_musetalk_*.py`)

### 1.1 `test_musetalk_model_loading.py`

**Purpose**: Verify MuseTalk model loading, caching, and device handling.

**Test Cases**:

| Test | Description | Mock Strategy |
|------|-------------|---------------|
| `test_model_downloads_with_hash_verification` | Model downloads from HF Hub with SHA256 verification | Mock `huggingface_hub.hf_hub_download` with temp file + known hash |
| `test_model_loads_on_cuda` | Model loads on CUDA when available | Mock `torch.cuda.is_available()=True`, `model.to('cuda')` |
| `test_model_loads_on_mps` | Model loads on MPS (Apple Silicon) | Mock `torch.backends.mps.is_available()=True` |
| `test_model_loads_on_cpu_fallback` | Model falls back to CPU when no GPU | Mock both CUDA/MPS unavailable |
| `test_lazy_loading_singleton` | Repeated calls return same model instance | Verify `id(model)` consistency |
| `test_corrupted_model_triggers_redownload` | Corrupted cache -> delete + re-download | Create corrupt file, mock re-download |
| `test_model_version_bump_invalidates_cache` | Model version change clears all cached models | Change version constant, verify reload |

**Fixtures**:
- `mock_hf_hub`: Patches `huggingface_hub` to use local test fixtures
- `mock_torch_devices`: Parameterized fixture for CUDA/MPS/CPU
- `temp_cache_dir`: Isolated cache directory per test

---

### 1.2 `test_musetalk_reference_frame.py`

**Purpose**: Verify reference frame extraction and face detection.

**Test Cases**:

| Test | Description |
|------|-------------|
| `test_extract_frame_16_9` | Extract frame from 1920x1080 video |
| `test_extract_frame_9_16` | Extract frame from 1080x1920 (portrait) |
| `test_extract_frame_4_3` | Extract frame from 1440x1080 |
| `test_extract_frame_1_1` | Extract frame from 1080x1080 |
| `test_face_detection_front_face` | Single front-facing face detected |
| `test_face_detection_side_profile` | Side profile detected (lower confidence) |
| `test_face_detection_multiple_faces_picks_largest` | Multiple faces -> largest by bounding box area |
| `test_no_face_detected_returns_structured_error` | Returns `{'error': 'no_face_detected', 'frame_index': N}` |
| `test_frame_index_returned_correctly` | Frame index matches requested timestamp |

**Mock Strategy**:
- Use `pytest-mock` to patch `cv2.VideoCapture` and `face_detection` (MediaPipe/OpenCV)
- Provide synthetic frames as numpy arrays with known face positions

---

### 1.3 `test_musetalk_audio_preprocessing.py`

**Purpose**: Verify audio preprocessing pipeline.

**Test Cases**:

| Test | Description |
|------|-------------|
| `test_stereo_to_mono_conversion` | 2-channel -> 1-channel (average channels) |
| `test_resample_44_1k_to_16k` | 44.1kHz -> 16kHz |
| `test_resample_48k_to_16k` | 48kHz -> 16kHz |
| `test_resample_8k_to_16k` | 8kHz -> 16kHz (upsample) |
| `test_duration_match_pad_short_audio` | Audio shorter than video -> pad with zeros |
| `test_duration_match_trim_long_audio` | Audio longer than video -> trim to video duration |
| `test_output_float32_range` | Output dtype=float32, values in [-1, 1] |

**Mock Strategy**:
- Generate synthetic audio with `numpy` / `scipy.signal.resample`
- Use `soundfile` for WAV read/write in temp files

---

### 1.4 `test_musetalk_cache.py`

**Purpose**: Verify caching behavior with content-addressable keys.

**Test Cases**:

| Test | Description |
|------|-------------|
| `test_cache_key_composition` | Key = `sha256(video) + sha256(audio) + model_version` |
| `test_cache_hit_same_inputs` | Identical inputs -> instant reuse (no inference) |
| `test_cache_miss_changed_audio` | Different translation -> regenerates |
| `test_cache_miss_changed_video` | Different source video -> regenerates |
| `test_cache_invalidation_model_version_bump` | Model version change clears all cache entries |
| `test_cache_persistence_across_restarts` | Cache survives process restart |
| `test_cache_size_limit_eviction` | LRU eviction when cache exceeds `MAX_CACHE_GB` |

**Implementation Details**:
- Cache directory: `OMNIVOICE_DATA_DIR/musetalk_cache/`
- Key format: `{video_hash[:16]}_{audio_hash[:16]}_v{model_version}.pt`
- Metadata file: `{key}.meta.json` with timestamps, sizes

---

### 1.5 `test_musetalk_inference.py` (with mocked model)

**Purpose**: Verify inference pipeline with mocked ML model.

**Test Cases**:

| Test | Description |
|------|-------------|
| `test_batched_inference_respects_batch_size` | Batch size 4 -> processes 4 frames at a time |
| `test_output_frames_256x256` | All output frames are 256x256 RGB |
| `test_output_frame_count_matches_audio_duration` | Frames = `ceil(audio_duration * 25)` (25 fps) |
| `test_fp16_path` | FP16 inference on CUDA |
| `test_fp32_path` | FP32 inference on CPU/MPS |
| `test_int8_path` | INT8 quantized inference (if supported) |
| `test_oom_retry_with_smaller_batch` | OOM -> retry with batch_size // 2 |

**Mock Strategy**:
- Create a `MockMuseTalkModel` class that:
  - Tracks call count, batch sizes received
  - Returns deterministic fake output tensors
  - Can simulate OOM on `n`th call
- Patch the model loading function to return the mock

---

## 2. Integration Tests (`tests/test_dub_lipsync_integration.py`)

**Purpose**: Full pipeline integration with real components (mocked ML).

### 2.1 `test_full_pipeline_upload_transcribe_translate_tts_lipsync_export`

- Upload video -> transcribe -> translate (EN->ES) -> TTS -> lip-sync -> export MP4
- Verify output video has lip-synced audio track
- Verify original audio preserved as secondary track

### 2.2 `test_multilanguage_independent_lipsync`

- Generate EN dub + lip-sync
- Generate ES dub + lip-sync (independently)
- Verify both lip-sync caches are separate
- Verify export can select either track

### 2.3 `test_abort_mid_generation_cleans_up_partial_output`

- Start lip-sync for 10-min video
- Abort at 30% via `DELETE /dub/lipsync/{id}`
- Verify no partial files remain in cache
- Verify job status = "aborted"

### 2.4 `test_failed_lipsync_fallback_to_original_video`

- Video with no detectable face
- Lip-sync fails with `no_face_detected`
- Export falls back to original video + dubbed audio (no lip-sync)
- User sees warning toast but export succeeds

### 2.5 `test_cache_hit_on_rerun_with_same_inputs`

- Run lip-sync for EN dub
- Re-run with same video + same EN audio
- Second run completes in <1 second (cache hit)
- Verify no model inference occurred

---

## 3. API Tests (`backend/tests/backend/api/routers/test_dub_lipsync.py`)

### 3.1 `test_post_dub_lipsync_returns_task_id`

- POST `/dub/lipsync/{job_id}` with `{"lang": "en", "track_id": "en"}`
- Returns `{"task_id": "lipsync_xxx", "status": "queued"}`
- Task appears in `/tasks/stream`

### 3.2 `test_sse_stream_emits_progress_events`

- Connect to `/tasks/stream?task_id=lipsync_xxx`
- Events: `queued` -> `loading_model` -> `extracting_frame` -> `preprocessing_audio` -> `inference` -> `encoding` -> `completed`
- Each event has `progress` (0-100) and `stage`

### 3.3 `test_get_dub_lipsync_status_returns_per_track_status`

- GET `/dub/lipsync-status/{job_id}`
- Returns `{"tracks": {"en": {"status": "completed", "cache_key": "..."}, "es": {"status": "pending"}}}`

### 3.4 `test_delete_dub_lipsync_clears_cache`

- DELETE `/dub/lipsync/{job_id}/en`
- Cache entry for EN removed
- Status returns `{"status": "not_started"}` for EN

---

## 4. E2E Tests (`tests/e2e/lipsync.spec.ts`)

### 4.1 `test_user_flow_generate_dub_click_lipsync_wait_export_verify`

1. Upload video -> generate EN dub
2. Click "Video lip-sync" button for EN track
3. Wait for progress modal (shows stages)
4. Click Export -> MP4
5. Verify video plays with lip-synced audio

### 4.2 `test_progress_modal_shows_stages_correctly`

- Modal shows: "Loading model" -> "Detecting face" -> "Processing audio" -> "Generating frames" -> "Encoding video"
- Progress bar advances smoothly
- Stage icons update

### 4.3 `test_error_handling_no_face_shows_toast_export_works`

- Upload video with no face (e.g., landscape)
- Click lip-sync -> error toast: "No face detected in video. Lip-sync unavailable."
- Export still works -> produces video with dubbed audio (no lip-sync)

### 4.4 `test_multilanguage_generate_lipsync_for_two_languages_export_both`

- Generate EN + ES dubs
- Generate lip-sync for both
- Export MP4 with both tracks selectable
- Verify both tracks have lip-sync

### 4.5 `test_use_video_lipsync_checkbox_in_export_panel`

- Export panel shows "Use video lip-sync" checkbox when track has lip-sync
- Unchecked -> exports original video + dubbed audio
- Checked -> exports lip-synced video

---

## 5. Frontend Tests (`electron/src/renderer/src/features/dub/__tests__/lipsync.test.tsx`)

### 5.1 `test_export_panel_shows_lipsync_section_when_track_exists`

- Render `DubExportPanel` with session containing lip-synced track
- Verify "Video lip-sync" section appears
- Verify checkbox is present

### 5.2 `test_status_badge_updates_via_sse`

- Mock SSE connection
- Verify status badge shows "Queued" -> "Processing" -> "Ready"
- Verify real-time updates

### 5.3 `test_generate_button_triggers_api_call`

- Click "Generate lip-sync" button
- Verify `apiJson.post('/dub/lipsync/{job_id}')` called
- Verify loading state during request

### 5.4 `test_localization_keys_render_correctly`

- Test all i18n keys in lip-sync UI
- Verify keys exist in all 21 locale files

---

## 6. Performance Benchmarks

### 6.1 Target Metrics

| Metric | Target | Measurement |
|--------|--------|-------------|
| 5-min video on RTX 3080 (FP16) | < 10 minutes | Wall-clock time |
| VRAM peak (FP16) | < 8 GB | `torch.cuda.max_memory_allocated()` |
| Cache hit latency | < 1 second | Time from request to "completed" |
| CPU fallback (5-min) | < 30 minutes | Wall-clock time |

### 6.2 Benchmark Test: `tests/benchmarks/test_musetalk_performance.py`

- Parameterized by device: CUDA, MPS, CPU
- Uses real model weights (downloaded once in CI)
- Reports: time, VRAM, CPU RAM, output quality (PSNR vs reference)

---

## 7. Mocking Strategy for ML Models

### 7.1 Model Mock Factory

```python
# tests/conftest.py additions

class MockMuseTalkModel:
    """Deterministic mock for MuseTalk model."""
    def __init__(self, *, fail_on_call: int | None = None, oom_on_call: int | None = None):
        self.call_count = 0
        self.fail_on_call = fail_on_call
        self.oom_on_call = oom_on_call
        self.received_batches = []

    def __call__(self, audio_batch, frame_batch):
        self.call_count += 1
        self.received_batches.append((len(audio_batch), audio_batch.shape))
        
        if self.oom_on_call and self.call_count == self.oom_on_call:
            raise torch.cuda.OutOfMemoryError("Mock OOM")
        if self.fail_on_call and self.call_count == self.fail_on_call:
            raise RuntimeError("Mock inference failure")
        
        # Return deterministic fake output: [batch, 3, 256, 256]
        batch_size = len(audio_batch)
        return torch.randn(batch_size, 3, 256, 256, dtype=torch.float32)

@pytest.fixture
def mock_musetalk_model(monkeypatch):
    mock = MockMuseTalkModel()
    monkeypatch.setattr("services.musetalk.model.load_model", lambda *a, **kw: mock)
    return mock
```

### 7.2 HF Hub Mock

```python
@pytest.fixture
def mock_hf_hub(monkeypatch, tmp_path):
    """Redirect HF downloads to local fixtures."""
    fixtures = tmp_path / "hf_fixtures"
    fixtures.mkdir()
    
    # Create fake model files with known hashes
    (fixtures / "musetalk.pth").write_bytes(b"fake_model_weights")
    (fixtures / "config.json").write_text('{"version": "1.0"}')
    
    def fake_download(repo_id, filename, **kwargs):
        return str(fixtures / filename)
    
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    return fixtures
```

### 7.3 Device Mocking

```python
@pytest.fixture(params=["cuda", "mps", "cpu"])
def mock_torch_device(request, monkeypatch):
    device = request.param
    if device == "cuda":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    elif device == "mps":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    else:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    return device
```

---

## 8. CI Integration

### 8.1 GPU Runner Configuration (`.github/workflows/test-musetalk.yml`)

```yaml
name: MuseTalk Tests

on:
  push:
    paths:
      - 'backend/services/musetalk/**'
      - 'backend/tests/test_musetalk_*.py'
      - 'tests/test_dub_lipsync_integration.py'
      - 'backend/tests/backend/api/routers/test_dub_lipsync.py'
      - 'tests/e2e/lipsync.spec.ts'
      - 'electron/src/renderer/src/features/dub/__tests__/lipsync.test.tsx'

jobs:
  unit-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: pip install -e .[test]
      - run: pytest backend/tests/test_musetalk_*.py -v --cov=services.musetalk

  integration-tests:
    runs-on: ubuntu-latest
    # Use self-hosted GPU runner or GPU-enabled cloud
    # Example: runs-on: [self-hosted, gpu, rtx3080]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
      - run: pip install -e .[test]
      - run: pytest tests/test_dub_lipsync_integration.py -v

  api-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
      - run: pip install -e .[test]
      - run: pytest backend/tests/backend/api/routers/test_dub_lipsync.py -v

  e2e-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: '20'
      - run: cd electron && npm ci
      - run: npx playwright install --with-deps chromium
      - run: npm run test:e2e -- tests/e2e/lipsync.spec.ts

  frontend-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
      - run: cd electron && npm ci
      - run: npm run test -- --run tests/lipsync.test.tsx

  benchmark:
    if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'
    runs-on: [self-hosted, gpu, rtx3080]
    steps:
      - uses: actions/checkout@v4
      - run: pip install -e .[test]
      - run: pytest tests/benchmarks/test_musetalk_performance.py -v --benchmark-json=bench.json
      - uses: actions/upload-artifact@v4
        with:
          name: musetalk-benchmarks
          path: bench.json
```

### 8.2 Coverage Targets

| Module | Target | Enforcement |
|--------|--------|-------------|
| `services.musetalk.model_loading` | 90% | `--cov-fail-under=90` |
| `services.musetalk.reference_frame` | 85% | `--cov-fail-under=85` |
| `services.musetalk.audio_preprocessing` | 90% | `--cov-fail-under=90` |
| `services.musetalk.cache` | 85% | `--cov-fail-under=85` |
| `services.musetalk.inference` | 80% | `--cov-fail-under=80` |
| `api.routers.dub_lipsync` | 85% | `--cov-fail-under=85` |
| Frontend lip-sync components | 80% | Vitest `--coverage` |

---

## 9. Test File Structure

```
backend/
├── services/
│   └── musetalk/
│       ├── __init__.py
│       ├── model_loading.py
│       ├── reference_frame.py
│       ├── audio_preprocessing.py
│       ├── cache.py
│       └── inference.py
├── tests/
│   ├── test_musetalk_model_loading.py
│   ├── test_musetalk_reference_frame.py
│   ├── test_musetalk_audio_preprocessing.py
│   ├── test_musetalk_cache.py
│   ├── test_musetalk_inference.py
│   └── backend/api/routers/
│       └── test_dub_lipsync.py
tests/
├── test_dub_lipsync_integration.py
├── benchmarks/
│   └── test_musetalk_performance.py
├── e2e/
│   └── lipsync.spec.ts
electron/
└── src/renderer/src/features/dub/__tests__/
    └── lipsync.test.tsx
```

---

## 10. Implementation Order (TDD)

1. **Types & Interfaces** (Day 1)
   - Define `MuseTalkConfig`, `LipSyncRequest`, `LipSyncStatus` types
   - Add to shared types / OpenAPI spec

2. **Unit Tests** (Day 1-2)
   - Write all 5 unit test files (RED)
   - Implement mocks in conftest.py

3. **Core Services** (Day 2-4)
   - Implement `model_loading.py` (GREEN)
   - Implement `reference_frame.py` (GREEN)
   - Implement `audio_preprocessing.py` (GREEN)
   - Implement `cache.py` (GREEN)
   - Implement `inference.py` (GREEN)

4. **API Router** (Day 4-5)
   - Write API tests (RED)
   - Implement `dub_lipsync.py` router (GREEN)

5. **Integration Tests** (Day 5)
   - Write integration test (RED)
   - Wire services together (GREEN)

6. **Frontend** (Day 5-6)
   - Write Vitest tests (RED)
   - Implement UI components (GREEN)

7. **E2E Tests** (Day 6)
   - Write Playwright tests (RED)
   - Verify full flow (GREEN)

8. **Benchmarks & CI** (Day 7)
   - Add benchmark test
   - Configure GPU CI
   - Verify coverage targets

---

## 11. Key Implementation Notes

### 11.1 Cache Invalidation
- Model version stored in `services/musetalk/__init__.py` as `MODEL_VERSION = "1.0"`
- Bump on any model architecture/weight change
- Cache key includes version -> automatic invalidation

### 11.2 Error Handling
- Structured error codes: `no_face_detected`, `model_load_failed`, `inference_failed`, `encoding_failed`
- Frontend maps codes to localized messages
- Export fallback: original video + dubbed audio (no lip-sync)

### 11.3 Progress Reporting
- Use existing `task_manager` + SSE infrastructure
- Stages: `queued`, `loading_model`, `extracting_frame`, `preprocessing_audio`, `inference`, `encoding`, `completed`
- Each stage emits progress 0-100

### 11.4 Device Selection
- Follow existing pattern from `model_manager.get_best_device()`
- Priority: CUDA -> MPS -> CPU
- FP16 on CUDA, FP32 on MPS/CPU
- INT8 optional (quantized model variant)

---

## 12. Localization Keys (21 locales)

Add to `electron/src/renderer/src/i18n/locales/*.json`:

```json
{
  "dub": {
    "lipsync": {
      "generate": "Generate lip-sync",
      "generating": "Generating lip-sync...",
      "ready": "Lip-sync ready",
      "failed": "Lip-sync failed",
      "noFace": "No face detected in video. Lip-sync unavailable.",
      "useLipSync": "Use video lip-sync",
      "stages": {
        "loadingModel": "Loading model...",
        "extractingFrame": "Detecting face...",
        "preprocessingAudio": "Processing audio...",
        "inference": "Generating frames...",
        "encoding": "Encoding video..."
      }
    }
  }
}
```

---

## 13. Acceptance Criteria

- [ ] All unit tests pass (pytest -v backend/tests/test_musetalk_*.py)
- [ ] Integration test passes (pytest tests/test_dub_lipsync_integration.py)
- [ ] API tests pass (pytest backend/tests/backend/api/routers/test_dub_lipsync.py)
- [ ] Frontend tests pass (npm test -- lipsync.test.tsx)
- [ ] E2E tests pass (npx playwright test lipsync.spec.ts)
- [ ] Coverage >= 80% for all new modules
- [ ] Benchmark: 5-min video < 10 min on RTX 3080 (FP16)
- [ ] VRAM < 8 GB peak
- [ ] Cache hit < 1 second
- [ ] All 21 locales have translations
- [ ] No hardcoded strings in UI
- [ ] Export fallback works when lip-sync fails

---

*Generated by Code Architect Agent for VoiceStudio MuseTalk Lip-Sync Integration*
