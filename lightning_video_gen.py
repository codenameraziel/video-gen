# Lightning AI Video Generation Script
# CogVideoX-2b for ocean boat video

import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video
import os

# Prompt
PROMPT = "A cute small wooden boat sailing on calm ocean waves, sunny day, cinematic lighting, 4k"
OUTPUT_FILE = "/content/boat_video.mp4"

print("=" * 50)
print("[LightningAI] Generating ocean boat video with CogVideoX-2b")
print("=" * 50)
print(f"Prompt: {PROMPT}")
print()

# Load pipeline
print("[LightningAI] Loading CogVideoX-2b...")
pipe = CogVideoXPipeline.from_pretrained(
    "THUDM/CogVideoX-2b",
    torch_dtype=torch.float16,
)

pipe.enable_model_cpu_offload()
print("[LightningAI] ✓ Model loaded")

# Generate video (480x360 for T4 compatibility)
print("[LightningAI] Generating video (480x360, 8fps, 12 steps)...")
video_frames = pipe(
    prompt=PROMPT,
    num_videos_per_prompt=1,
    num_inference_steps=12,
    guidance_scale=6.0,
    height=360,
    width=480,
).frames[0]

print("[LightningAI] Exportando vídeo...")
export_to_video(video_frames, OUTPUT_FILE, fps=8)

# Check result
file_size = os.path.getsize(OUTPUT_FILE)
print(f"[LightningAI] ✓ Vídeo salvo: {OUTPUT_FILE}")
print(f"[LightningAI] Tamanho: {file_size} bytes ({file_size/1024:.1f} KB)")
