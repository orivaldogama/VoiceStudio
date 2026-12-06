import React, { useState, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { Modal, Spin, Alert, message } from 'antd';
import { useEventSource } from '@ui5/eventsource';

export interface DubLipSyncProgressProps {
  jobId: string;
  langCode: string;
  initialStage?: string;
}

export const DubLipSyncProgressModal: React.FC<DubLipSyncProgressProps> = ({
  jobId,
  langCode,
  initialStage,
}) => {
  const { t } = useTranslation();
  const [visible, setVisible] = useState(false);
  const [stage, setStage] = useState(initialStage || 'extract_ref');
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [completed, setCompleted] = useState(false);

  // SSE connection
  const { start, stop, ready } = useEventSource(
    `/dub/lipsync/${jobId}/${langCode}/progress`,
    {
      onMessage: (event: MessageEvent) => {
        const data = event.data;
        try {
          const parsed = JSON.parse(data);
          setStage(parsed.stage || stage);
          setProgress(parsed.progress || progress);
          if (parsed.error) {
            setError(parsed.error);
            setCompleted(true);
          }
          if (parsed.video_path) {
            setCompleted(true);
          }
        } catch {
          // ignore parse errors
        }
      },
      onOpen: () => {
        setVisible(true);
      },
      onClose: () => {
        setVisible(false);
      },
    }
  );

  // Close on escape
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setVisible(false);
      }
    };
    document.addEventListener('keydown', handler);
    return () => document.removeEventListener('keydown', handler);
  }, [visible]);

  if (!visible) return null;

  const progressPercent = Math.min(progress, 100);

  return (
    <Modal
      title={t('dub.lip_sync_generating')}
      visible={visible}
      onOk={() => setVisible(false)}
      onCancel={() => setVisible(false)}
      footer={null}
    >
      <Spin spinning={progress < 100} size="large">
        <div className="progress-container">
          <div className="progress-header">
            <span className="stage-name">{t(`dub.lip_sync_stage_${stage}`)}</span>
            <span className="progress-percent">{progressPercent}%</span>
          </div>
          <div className="progress-bar">
            <div
              className="progress-fill"
              style={{ width: `${progressPercent}%` }}
            />
          </div>
        </div>

        {error && (
          <Alert
            type="error"
            description={error}
            onClose={() => setError(null)}
          />
        )}

        {completed && !error && (
          <div>
            <span>{t('dub.lip_sync_complete')}</span>
            {videoPath && (
              <a
                href={videoPath}
                target="_blank"
                rel="noopener noreferrer"
                style={{ marginLeft: '10px', color: 'blue' }}>
                {t('dub.download')}
              </a>
            )}
          </div>
        )}

        {error && (
          <Button
            danger
            style={{ marginTop: '10px' }}
            onClick={() => setVisible(false)}
          >
            {t('dub.close')}
          </Button>
        )}

        {completed && error && (
          <div>
            <span>{t('dub.lip_sync_failed')}: {error}</span>
            <Button
              danger
              style={{ marginTop: '10px' }}
              onClick={() => setVisible(false)}
            >
              {t('dub.close')}
            </Button>
          </div>
        )}
      </div>
    </Modal>
  );
};
