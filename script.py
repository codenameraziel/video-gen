import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video
import os

# Prompt: barquinho no oceano
PROMPT = os.environ.get("VIDEO_PROMPT", "A cute small wooden boat sailing on calm ocean waves, sunny day, cinematic lighting, 4k")
OUTPUT_FILE = "generated_video.mp4"

print(f"[CogVideoX] Generating ocean boat video...")
print(f"[CogVideoX] Prompt: {PROMPT}")

pipe = CogVideoXPipeline.from_pretrained(
    "THUDM/CogVideoX-2b",
    torch_dtype=torch.float16,
)

pipe.enable_model_cpu_offload()

# 640x480 resolution, 20 steps (o que funcionou no T1)
# 8 FPS, guidance 6.0
print(f"[CogVideoX] Generating video at 640x480 (480p, 8fps, 20 steps)...")
video_frames = pipe(
    prompt=PROMPT,
    num_videos_per_prompt=1,
    num_inference_steps=20,
    guidance_scale=6.0,
).frames[0]

print(f"[CogVideoX] Saving video...")
export_to_video(video_frames, OUTPUT_FILE, fps=8)
print("[CogVideoX] Done! ✅")
