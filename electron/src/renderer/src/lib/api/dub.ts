import { apiJson } from './client';
import type { LipSyncTrack, LipSyncProgressEvent } from '@/features/dub/dub-lip-sync';

/** Start lip-sync generation for a dubbed track. Returns task ID for SSE tracking. */
export async function generateLipSync(
  jobId: string,
  langCode: string,
  forceRegenerate = false
): Promise<{ taskId: string }> {
  return apiJson(`/dub/lipsync/${encodeURIComponent(jobId)}?lang_code=${encodeURIComponent(langCode)}&force_regenerate=${forceRegenerate}`, {
    method: 'POST',
  });
}

/** Get lip-sync status for all tracks in a job. */
export async function getLipSyncStatus(jobId: string): Promise<Record<string, LipSyncTrack>> {
  const res = await apiJson(`/dub/lipsync-status/${encodeURIComponent(jobId)}`);
  return res.tracks || {};
}

/** Clear lip-sync cache for a specific language. */
export async function clearLipSyncCache(jobId: string, langCode: string): Promise<void> {
  await apiJson(`/dub/lipsync/${encodeURIComponent(jobId)}/${encodeURIComponent(langCode)}`, {
    method: 'DELETE',
  });
}

/** Get the lip-synced video URL for preview/download. */
export function getLipSyncVideoUrl(jobId: string, langCode: string): string {
  return `/dub/lipsync-video/${encodeURIComponent(jobId)}/${encodeURIComponent(langCode)}`;
}

/**
 * Stream lip-sync progress via SSE.
 * Calls onEvent for each progress update. Returns a cancel function.
 */
export function streamLipSyncProgress(
  jobId: string,
  langCode: string,
  onEvent: (event: LipSyncProgressEvent) => void,
  signal?: AbortSignal
): () => void {
  const url = `/dub/lipsync/${encodeURIComponent(jobId)}/${encodeURIComponent(langCode)}/progress`;
  const eventSource = new EventSource(url);
  
  eventSource.onmessage = (e) => {
    try {
      const data = JSON.parse(e.data);
      onEvent(data);
      if (data.stage === 'done' || data.error) {
        eventSource.close();
      }
    } catch {
      // ignore parse errors
    }
  };
  
  eventSource.onerror = () => {
    eventSource.close();
  };
  
  if (signal) {
    signal.addEventListener('abort', () => eventSource.close());
  }
  
  return () => eventSource.close();
}
