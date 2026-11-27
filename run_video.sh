#!/bin/bash
# Uso: ./run_video.sh "seu prompt aqui"

PROJECT_DIR="/home/delta/.openclaw/workspace/video-gen"
KAGGLE_USER="codebameraziel"
KAGGLE_KERNEL="openclaw-video-generator-v2"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

PROMPT="$1"
if [ -z "$PROMPT" ]; then
  echo "Uso: $0 <prompt>"
  exit 1
fi

echo "🦞 [OpenClaw] Gerando video para: $PROMPT"
echo "🦞 [OpenClaw] Salvo em: $PROJECT_DIR/history/video_${TIMESTAMP}.mp4"

# Update script with new prompt via environment variable
export VIDEO_PROMPT="$PROMPT"

# Push to Kaggle (version increment automatically)
echo "🚀 Enviando para Kaggle..."
~/.local/bin/kaggle kernels push -p "$PROJECT_DIR" 2>&1

echo "🧠 Aguardando status do kernel..."
STATUS="QUEUED"
while [ "$STATUS" != "COMPLETE" ] && [ "$STATUS" != "ERROR" ]; do
  sleep 30
  STATUS=$(~/.local/bin/kaggle kernels status "$KAGGLE_USER/$KAGGLE_KERNEL" 2>&1 | grep -oP 'KernelWorkerStatus\.\K[A-Z]+' || echo "QUEUED")
  echo "   Status atual: $STATUS"
done

if [ "$STATUS" = "COMPLETE" ]; then
  # Download output
  ~/.local/bin/kaggle kernels output "$KAGGLE_USER/$KAGGLE_KERNEL" -p "$PROJECT_DIR/output" 2>&1
  mv "$PROJECT_DIR/output/generated_video.mp4" "$PROJECT_DIR/history/video_${TIMESTAMP}.mp4"
  echo "✅ Video salvo em: $PROJECT_DIR/history/video_${TIMESTAMP}.mp4"
else
  echo "❌ Erro no processamento do kernel"
fi
