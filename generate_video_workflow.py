#!/usr/bin/env python3
"""
GitHub Actions Video Generator
Receives prompt via environment variables or args
"""

import os
import sys
import json
from datetime import datetime
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

def main():
    # Get parameters
    prompt = os.environ.get('PROMPT', '''A cute small wooden boat sailing on calm ocean waves, sunny day, cinematic lighting, 4k''')
    resolution = os.environ.get('RESOLUTION', '480x360')
    
    # Parse resolution
    try:
        width, height = [int(x) for x in resolution.split('x')]
    except:
        width, height = 480, 360
    
    # Output filename
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f"video_{timestamp}.mp4"
    
    print(f"🤖 Video Generator")
    print(f"=" * 50)
    print(f"Prompt: {prompt}")
    print(f"Resolution: {width}x{height}")
    print(f"Output: {output_file}")
    print(f"=" * 50)
    
    # Load model
    print("[Setup] Loading CogVideoX-2b...")
    pipe = CogVideoXPipeline.from_pretrained(
        "THUDM/CogVideoX-2b",
        torch_dtype=torch.float16,
    )
    pipe.enable_model_cpu_offload()
    print("[Setup] Model loaded ✓")
    
    # Generate video
    print(f"[Generate] Creating video...")
    video = pipe(
        prompt=prompt,
        num_inference_steps=12,
        guidance_scale=6.0,
        height=height,
        width=width
    ).frames[0]
    
    # Export
    export_to_video(video, output_file, fps=8)
    print(f"[Done] Video saved: {output_file}")
    
    # Output metadata for next steps
    metadata = {
        "file": output_file,
        "prompt": prompt,
        "resolution": resolution,
        "timestamp": timestamp
    }
    with open('metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
