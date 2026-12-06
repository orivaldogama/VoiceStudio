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
EOF
echo "Created dub-lip-sync.ts"