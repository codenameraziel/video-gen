# Lightning AI - Video Generation

## Passos:

1. Acesse: https://lightning.ai
2. Login → Studios → New Notebook
3. Copie o conteúdo de lightning_video_gen.py
4. Execute no notebook
5. Download do vídeo em /content/boat_video.mp4

## Alternativa direta:

```bash
# Copiar e colar no notebook Lightning AI:
import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b", torch_dtype=torch.float16)
pipe.enable_model_cpu_offload()

video = pipe(prompt="A cute small wooden boat sailing...", num_inference_steps=12, guidance_scale=6.0, height=360, width=480).frames[0]
export_to_video(video, "boat_video.mp4", fps=8)
```

## Resultados esperados:
- Tempo: 5-8 minutos
- Tamanho: ~500KB
- Qualidade: Alta (CogVideoX-2b)
