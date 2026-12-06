import React, { useState, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { Button, Badge, Icon, Tooltip } from '@ui5/primitive';
import { cn } from '@/lib/utils';
import { DubLipSyncProgressModal } from './DubLipSyncProgressModal';

export interface LipSyncTrackProps {
  langCode: string;
  langName: string;
  status: 'idle' | 'generating' | 'ready' | 'failed';
  progress: number;
  stage: string;
  videoPath?: string;
  onGenerate: () => void;
  onClearCache: () => void;
  onViewLipSync: () => void;
}

export const DubLipSyncTrack: React.FC<LipSyncTrackProps> = ({
  langCode,
  langName,
  status,
  progress,
  stage,
  videoPath,
  onGenerate,
  onClearCache,
  onViewLipSync,
}) => {
  const { t } = useTranslation();

  const [isViewingLipSync, setIsViewingLipSync] = useState(false);

  const statusClass = status === 'ready' ? 'bg-green-100 text-green-800' :
                      status === 'generating' ? 'bg-yellow-100 text-yellow-800' :
                      status === 'failed' ? 'bg-red-100 text-red-800' :
                      'bg-gray-100 text-gray-700';

  const statusText = {
    idle: t('dub.lip_sync_status_not_generated'),
    generating: t('dub.lip_sync_status_generating'),
    ready: t('dub.lip_sync_status_ready'),
    failed: t('dub.lip_sync_status_failed'),
  }[status];

  const handleViewLipSync = () => {
    setIsViewingLipSync(true);
    onViewLipSync();
  };

  return (
    <div className="flex items-center gap-2">
      <Badge
        status={statusClass}
        statusText={statusText}
      />

      <Button
        size="small"
        onClick={onGenerate}
        disabled={status !== 'idle'}
        title={t('dub.lip_sync_generate')}
      >
        {t('dub.lip_sync_generate')}
      </Button>

      {status === 'ready' && (
        <>
          <Button
            size="small"
            onClick={onClearCache}
            title={t('dub.lip_sync_clear')}
          >
            {t('dub.lip_sync_clear')}
          </Button>
          <Button
            size="small"
            onClick={handleViewLipSync}
            title={t('dub.use_lip_sync')}
          >
            {t('dub.use_lip_sync')}
          </Button>
        </>
      )}

      <Tooltip content={t('dub.lip_sync_hint')}>
        <Button
          size="small"
          onClick={() => setIsViewingLipSync(true)}
          title={t('dub.use_lip_sync')}
        >
          <Icon name="eye" />
        </Button>
      </Tooltip>
    </div>
  );
}
EOF
echo "Created DubLipSyncTrack.tsx"