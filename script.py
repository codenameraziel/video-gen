import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
import os

# Prompt: barquinho no oceano
PROMPT = os.environ.get("VIDEO_PROMPT", "A cute small wooden boat sailing on calm ocean waves, sunny day, cinematic lighting, 4k")
OUTPUT_FILE = "generated_video.mp4"

print(f"[AnimateDiff LCM] Generating ocean boat video...")
print(f"[AnimateDiff LCM] Prompt: {PROMPT}")

# SVD pipeline with CPU offload (same that worked before)
pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2img",
    torch_dtype=torch.float16,
    variant="fp16",
)

pipe.enable_model_cpu_offload()

# Use same parameters as the successful boat_ocean run (24 frames, 12 steps, guidance 3.5)
print(f"[AnimateDiff LCM] Generating video at 640x480 (480p, 8fps, 12 steps, guidance 3.5)...")
video_frames = pipe(
    prompt=PROMPT,
    num_inference_steps=12,
    guidance_scale=3.5,
    height=480,
    width=640,
).frames[0]

print(f"[AnimateDiff LCM] Saving video...")
export_to_video(video_frames, OUTPUT_FILE, fps=8)
print("[AnimateDiff LCM] Done! ✅")
