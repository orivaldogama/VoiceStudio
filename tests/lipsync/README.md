# MuseTalk Lip-Sync Tests

Testes para a integração de lip-sync (MuseTalk) no VoiceStudio.

## Estrutura

```
tests/lipsync/
├── README.md           # Este arquivo
├── fixtures/           # Dados de teste (vídeos, áudios sintéticos)
├── e2e/                # Testes end-to-end (Playwright)
└── unit/               # Testes unitários (pytest)
```

## Fixtures

- `sample_video.mp4` — vídeo de teste com rosto (gerado sinteticamente)
- `sample_audio.wav` — áudio dublado de teste (16kHz mono)
- `expected_frames/` — frames esperados para comparação

## Como rodar

```bash
# Unitários
python -m pytest backend/tests/test_musetalk_*.py -v

# E2E
npx playwright test tests/e2e/lipsync.spec.ts
```

## Para o OpenCode (code agent)

Esta pasta serve como base para testes automatizados. O agente pode:
1. Adicionar novos fixtures em `fixtures/`
2. Criar novos testes E2E em `e2e/`
3. Adicionar testes unitários em `unit/`
4. Modificar o código do MuseTalk em `backend/services/musetalk/`
