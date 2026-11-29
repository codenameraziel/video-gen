import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video
import os

# Prompt: barquinho no oceano
PROMPT = os.environ.get("VIDEO_PROMPT", "A cute small wooden boat sailing on calm ocean waves, sunny day, cinematic lighting, 4k")
OUTPUT_FILE = "generated_video.mp4"

print(f"[CogVideoX-2b] Generating ocean boat video...")
print(f"[CogVideoX-2b] Prompt: {PROMPT}")

# Load pipeline with optimizations
pipe = CogVideoXPipeline.from_pretrained(
    "THUDM/CogVideoX-2b",
    torch_dtype=torch.float16,
)

pipe.enable_model_cpu_offload()

# Reduzir resolução para 480x360 (menos VRAM)
print(f"[CogVideoX-2b] Generating video at 480x360 (480p, 8fps, 20 steps)...")
video_frames = pipe(
    prompt=PROMPT,
    num_videos_per_prompt=1,
    num_inference_steps=20,
    guidance_scale=6.0,
    height=360,
    width=480,
).frames[0]

print(f"[CogVideoX-2b] Saving video...")
export_to_video(video_frames, OUTPUT_FILE, fps=8)
print("[CogVideoX-2b] Done! ✅")
