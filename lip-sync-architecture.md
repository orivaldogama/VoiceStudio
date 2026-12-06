# Architecture: MuseTalk Video Lip-Sync Feature

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Per-track lip-sync state in `DubSession.lipsync`** | Matches existing per-language track pattern (`tracks`, `speechPreviews`, `publishedRevisionByLang`); avoids coupling to job-level state |
| **SSE progress modal as separate component** | Reusable for other long-running operations; keeps export panel clean; follows existing `Dialog` pattern from `dub-generation-review.tsx` |
| **Rename `strict_slot` → "Audio lip-sync" in UI only** | Backward compatibility: the timing strategy enum value stays `strict_slot`; only the display label and hint change |
| **Lip-sync generation is post-dub step** | Only available when `session.tracks` includes the language (dubbed audio exists); matches export panel's `track` selection logic |
| **`useVideoLipSync` checkbox in export preferences** | Follows existing `DubExportPreferences` pattern (`burn`, `dual`, `karaoke`); persisted in localStorage via `setDubExportPreferences` |
| **Progress stages mirror backend pipeline** | Backend stages: `extract_ref` → `preprocess_audio` → `generate_frames` → `paste_back` → `done`; frontend reflects these directly |
| **Cancel via `/dub/abort` endpoint** | Consistent with existing cancellation pattern (`dubCancelling` store, `controller.abort()`) |

---

## Files to Create

| File | Purpose | Priority |
|------|---------|----------|
| `electron/src/renderer/src/features/dub/dub-lip-sync.ts` | Types, store, actions for lip-sync state | P0 |
| `electron/src/renderer/src/features/dub/components/DubLipSyncTrack.tsx` | Per-track lip-sync UI (status, buttons) in export panel | P0 |
| `electron/src/renderer/src/features/dub/components/DubLipSyncProgressModal.tsx` | SSE-driven progress modal with stage indicator | P0 |
| `electron/src/renderer/src/lib/api/dub.ts` | API client methods for lip-sync endpoints | P0 |
| `electron/src/renderer/src/features/dub/dub-export-panel.tsx` | **Modify**: integrate `DubLipSyncTrack` per track | P0 |
| `electron/src/renderer/src/features/dub/dub-generation-review.tsx` | **Modify**: add lip-sync status column + preview button | P1 |
| `electron/src/renderer/src/features/dub/dub-timing-panel.tsx` | **Modify**: rename `strict_slot` label + add info tip | P1 |
| `electron/src/renderer/src/i18n/locales/*.json` (21 files) | **Modify**: add localization keys | P0 |
| `tests/test_lip_sync_ui.py` | Playwright E2E test for lip-sync flow | P1 |

---

## Files to Modify

| File | Changes | Priority |
|------|---------|----------|
| `dub-session.ts` | Add `LipSyncStatus`, `LipSyncTrack`, `lipsync` record to `DubSession`; add `setDubLipSync`, `clearLipSyncCache` actions | P0 |
| `dub-export.ts` | Add `useVideoLipSync` to `DubExportPreferences`; include in `dubExportRequest` query params | P0 |
| `dub-export-panel.tsx` | Render `DubLipSyncTrack` for each dubbed track; pass `useVideoLipSync` preference | P0 |
| `dub-generation-review.tsx` | Add lip-sync status badge per language; add preview button when `status === 'ready'` | P1 |
| `dub-timing-panel.tsx` | Change `modeKey('strict_slot')` from `'lip_sync'` to `'audio_lip_sync'`; add info tip explaining difference | P1 |
| `dub-export.test.ts` | Update export request tests for `useVideoLipSync` param | P1 |
| `dub-session.test.ts` | Add tests for lip-sync state transitions | P1 |

---

## Data Flow

```
User clicks "Generate lip-sync" (DubLipSyncTrack)
    │
    ▼
dub-lip-sync.ts: setLipSyncGenerating(jobId, langCode)
    │
    ▼
API: POST /dub/lip-sync/{jobId}/{langCode} (forceRegenerate?)
    │
    ▼
Backend returns 202 Accepted + taskId
    │
    ▼
Frontend opens DubLipSyncProgressModal
    │
    ▼
SSE: GET /dub/lip-sync/{jobId}/{langCode}/progress (streamLipSyncProgress)
    │
    ├─▶ stage: "extract_ref"     → progress 10%
    ├─▶ stage: "preprocess_audio" → progress 30%
    ├─▶ stage: "generate_frames"  → progress 60%
    ├─▶ stage: "paste_back"       → progress 90%
    └─▶ stage: "done"             → progress 100%, videoPath returned
    │
    ▼
dub-lip-sync.ts: setLipSyncReady(jobId, langCode, videoPath)
    │
    ▼
Export panel: "Use video lip-sync" checkbox enabled (default checked)
    │
    ▼
User clicks Export → dubExportRequest includes `use_video_lip_sync=true`
    │
    ▼
Backend serves lip-synced video instead of original
```

---

## TypeScript Interfaces

### `dub-lip-sync.ts` (new file)

```typescript
export type LipSyncStatus = 'idle' | 'generating' | 'ready' | 'failed';

export interface LipSyncTrack {
  status: LipSyncStatus;
  progress: number;           // 0-100
  stage: string;              // backend stage name
  error?: string;             // only when status === 'failed'
  videoPath?: string;         // only when status === 'ready'
  taskId?: string;            // backend task ID for cancellation
}

export interface LipSyncProgressEvent {
  stage: 'extract_ref' | 'preprocess_audio' | 'generate_frames' | 'paste_back' | 'done';
  progress: number;           // 0-100
  video_path?: string;        // only on 'done'
  error?: string;             // only on error
}
```

### `dub-session.ts` additions

```typescript
// Add to DubSession interface:
lipsync?: Record<string, LipSyncTrack>;  // key = langCode

// Add actions:
export const setDubLipSync = (langCode: string, track: Partial<LipSyncTrack>) => { ... };
export const clearLipSyncCache = (langCode: string) => { ... };
```

### `dub-export.ts` additions

```typescript
export interface DubExportPreferences {
  // ...existing fields
  useVideoLipSync?: boolean;   // default true when lip-sync ready
}

// In dubExportRequest:
if (format === 'mp4' && preferences.useVideoLipSync && track !== 'original') {
  query.set('use_video_lip_sync', 'true');
}
```

---

## API Client (`lib/api/dub.ts`)

```typescript
import { apiJson, consumeTaskStream } from '@/lib/api/client';
import type { LipSyncTrack, LipSyncProgressEvent } from '@/features/dub/dub-lip-sync';

export async function generateLipSync(
  jobId: string,
  langCode: string,
  forceRegenerate = false
): Promise<{ taskId: string }> {
  return apiJson(`/dub/lip-sync/${encodeURIComponent(jobId)}/${encodeURIComponent(langCode)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ force_regenerate: forceRegenerate }),
  });
}

export async function getLipSyncStatus(jobId: string): Promise<Record<string, LipSyncTrack>> {
  return apiJson(`/dub/lip-sync/status/${encodeURIComponent(jobId)}`);
}

export function streamLipSyncProgress(
  jobId: string,
  langCode: string,
  onEvent: (event: LipSyncProgressEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  return consumeTaskStream(
    `/dub/lip-sync/${encodeURIComponent(jobId)}/${encodeURIComponent(langCode)}/progress`,
    onEvent,
    signal
  );
}

export async function clearLipSyncCache(jobId: string, langCode: string): Promise<void> {
  await apiJson(`/dub/lip-sync/${encodeURIComponent(jobId)}/${encodeURIComponent(langCode)}`, {
    method: 'DELETE',
  });
}
```

---

## Component Hierarchy

```
DubExportPanel
├── DubLipSyncTrack (per track in session.tracks)
│   ├── StatusBadge (icon + label)
│   ├── GenerateButton → opens DubLipSyncProgressModal
│   ├── ClearCacheButton (visible when ready)
│   └── UseVideoLipSyncCheckbox (checked by default when ready)
│
DubGenerationReview
├── TargetPlan (per language)
│   ├── LipSyncStatusBadge
│   └── LipSyncPreviewButton (when ready)
│
DubTimingPanel
├── Segmented control: "Audio lip-sync" (was "Lip sync")
│   └── DubInfoTip: "Aligns audio duration only. For visual lip-sync where mouth matches speech, use Video lip-sync in Export panel."
│
DubLipSyncProgressModal (Dialog)
├── ProgressBar (0-100%)
├── StageIndicator (Extracting reference → Preprocessing audio → Generating frames → Pasting back → Done)
├── CancelButton → POST /dub/abort
└── ErrorDisplay + RetryButton (when failed)
```

---

## Localization Keys (add to all 21 `*.json` files)

```json
{
  "dub": {
    "lip_sync_video": "Video lip-sync",
    "lip_sync_video_hint": "Generate a new video where mouth movements match the dubbed audio",
    "lip_sync_status_not_generated": "Not generated",
    "lip_sync_status_generating": "Generating…",
    "lip_sync_status_ready": "Ready",
    "lip_sync_status_failed": "Failed",
    "lip_sync_generate": "Generate lip-sync",
    "lip_sync_clear": "Clear cache",
    "lip_sync_stage_extract_ref": "Extracting reference frame…",
    "lip_sync_stage_preprocess_audio": "Preprocessing audio…",
    "lip_sync_stage_generate_frames": "Generating video frames…",
    "lip_sync_stage_paste_back": "Compositing result…",
    "lip_sync_stage_done": "Complete",
    "lip_sync_cancel": "Cancel",
    "lip_sync_retry": "Retry",
    "timing_audio_lip_sync": "Audio lip-sync",
    "timing_audio_lip_sync_hint": "Aligns audio duration only. For visual lip-sync where mouth matches speech, use Video lip-sync in Export panel."
  },
  "export": {
    "lip_sync_video": "Use video lip-sync",
    "lip_sync_video_hint": "Export the lip-synced video instead of the original"
  }
}
```

> **Note**: `timing_lip_sync` → `timing_audio_lip_sync` rename; `timing_lip_sync_hint` → `timing_audio_lip_sync_hint` with new text. Old keys can be kept for backward compat or removed after verifying no other references.

---

## Integration Points

| Component | Integration |
|-----------|-------------|
| `DubExportPanel` | Import `DubLipSyncTrack`; render inside track toggles section (after `tracks.map`); read `preferences.useVideoLipSync` |
| `DubGenerationReview` | Import `useDubSession`; read `session.lipsync?.[langCode]?.status`; add column in plan section |
| `DubTimingPanel` | Change `modeKey('strict_slot')` to return `'audio_lip_sync'`; add `DubInfoTip` with new hint key |
| `dub-export.ts` | `dubExportRequest` includes `use_video_lip_sync` when format=mp4, track≠original, preference=true |
| `dub-session.ts` | `lipsync` record persisted in localStorage draft (like `speechPreviews`); cleared on session reset |

---

## Build Sequence

1. **Types & Store** — `dub-lip-sync.ts` with `LipSyncStatus`, `LipSyncTrack`, store, actions
2. **API Client** — `lib/api/dub.ts` with 4 methods + `consumeTaskStream` usage
3. **Session Integration** — Add `lipsync` to `DubSession`, `setDubLipSync`, `clearLipSyncCache` in `dub-session.ts`
4. **Export Preferences** — Add `useVideoLipSync` to `DubExportPreferences` and `dubExportRequest` in `dub-export.ts`
5. **Progress Modal** — `DubLipSyncProgressModal.tsx` (Dialog + SSE consumer)
6. **Track Component** — `DubLipSyncTrack.tsx` (status badge, buttons, checkbox)
7. **Export Panel** — Integrate `DubLipSyncTrack` per track in `dub-export-panel.tsx`
8. **Generation Review** — Add lip-sync status + preview in `dub-generation-review.tsx`
9. **Timing Panel** — Rename label + add info tip in `dub-timing-panel.tsx`
10. **Localization** — Add keys to all 21 locale files (scripted)
11. **Tests** — Update `dub-export.test.ts`, `dub-session.test.ts`; add `test_lip_sync_ui.py`

---

## Backend Contract (for reference)

```
POST   /dub/lip-sync/{jobId}/{langCode}          → { taskId }
GET    /dub/lip-sync/status/{jobId}              → { [langCode]: LipSyncTrack }
GET    /dub/lip-sync/{jobId}/{langCode}/progress → SSE stream of LipSyncProgressEvent
DELETE /dub/lip-sync/{jobId}/{langCode}          → 204
POST   /dub/abort                                 → { taskId } (cancels any running task)
```

Export endpoint adds query param: `use_video_lip_sync=true` (only when format=mp4, track≠original)
