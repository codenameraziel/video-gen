import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image
import requests
from io import BytesIO
import os
import base64

# Prompt and image
PROMPT = os.environ.get("VIDEO_PROMPT", "make it cinematic")
IMAGE_PATH = os.environ.get("VIDEO_IMAGE_PATH", "/kaggle/input/example-images/blackfriday_vorix.jpg")
OUTPUT_FILE = "generated_video.mp4"

print(f"[OpenClaw] Image-to-Video com SVD")
print(f"[OpenClaw] Prompt: {PROMPT}")

# Check if image exists, otherwise try to download
if os.path.exists(IMAGE_PATH):
    print(f"[OpenClaw] Carregando imagem local: {IMAGE_PATH}")
    img = Image.open(IMAGE_PATH).convert("RGB")
elif IMAGE_PATH.startswith("data:"):
    print(f"[OpenClaw] Decode base64 image from data URI")
    # Handle data:image/jpeg;base64,...
    try:
        header, data = IMAGE_PATH.split(',', 1)
        img = Image.open(BytesIO(base64.b64decode(data))).convert("RGB")
    except:
        # Try URL
        img = Image.open(BytesIO(requests.get(IMAGE_PATH).content)).convert("RGB")
else:
    # Try to download image from URL
    print(f"[OpenClaw] Tentando baixar imagem de: {IMAGE_PATH}")
    try:
        img = Image.open(BytesIO(requests.get(IMAGE_PATH, timeout=30).content)).convert("RGB")
    except Exception as e:
        print(f"Erro ao carregar imagem: {e}")
        # Criar uma imagem placeholder azul
        print("[OpenClaw] Criando imagem placeholder azul")
        img = Image.new('RGB', (720, 1280), color='blue')

print(f"[OpenClaw] Tamanho da imagem: {img.size}")

# Convert to correct format if needed (SVD expects landscape)
if img.height > img.width:
    img = img.rotate(90, expand=True)

# Load SVD pipeline
pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid",
    torch_dtype=torch.float16
)
pipe.enable_model_cpu_offload()

# Generate video
print(f"[OpenClaw] Gerando video...")
video_frames = pipe(
    prompt=PROMPT,
    image=img,
).frames[0]

print(f"[OpenClaw] Salvando video...")
export_to_video(video_frames, OUTPUT_FILE, fps=8)
print("[OpenClaw] Concluido!")
