# OpenClaw Video Generator
Sistema automatizado de geração de vídeos usando **CogVideoX-2b** no **Kaggle GPUs (T4)**.

## Estrutura
```
video-gen/
├── script.py              # Código do modelo (CogVideoX-2b)
├── kernel-metadata.json   # Metadados do kernel Kaggle
├── run_video.sh           # Wrapper Bash para facilitar o uso
├── output/                # Diretório temporário de downloads
└── history/               # Vídeos gerados e salvos (histórico)
```

## Uso
```bash
# Gerar um vídeo
./run_video.sh "um robô lobster programando em Python, estilo cyberpunk, 4k"

# Ou via Python
VIDEO_PROMPT="seu prompt aqui" kaggle kernels push
```

## Resposta
- 25 passos de inferência, 8 FPS
- VRAM otimizada para T4 (15GB)
- Resposta em ~8 minutos
