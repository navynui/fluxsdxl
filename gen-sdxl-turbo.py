import os
import time
import argparse
import torch
import warnings
from datetime import datetime
from diffusers import AutoPipelineForText2Image
from PIL import Image

# Suppress the Siglip/Processor warnings to keep terminal clean
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Siglip2ImageProcessorFast.*")

# --- Configuration ---
MODEL_ID = "stabilityai/sdxl-turbo"
OUTPUT_DIR = "./output"

def get_args():
    parser = argparse.ArgumentParser(description="SDXL Turbo Generator")
    parser.add_argument("-p", "--prompt", type=str, required=True, help="The prompt")
    parser.add_argument("-n", "--negative", type=str, default="extra fingers, deformed, blurry, grainy, watermark", help="Negative prompt")
    parser.add_argument("-r", "--resolution", type=str, default="1024x1024", help="WxH")
    parser.add_argument("-s", "--steps", type=int, default=4, help="Steps (1-4 for Turbo)")
    return parser.parse_args()

def generate():
    args = get_args()
    
    try:
        width, height = map(int, args.resolution.lower().split('x'))
    except ValueError:
        print("Error: Resolution must be WxH (e.g. 1024x768)")
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    
    print(f"--- Loading {MODEL_ID} ---")
    
    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL_ID,
        torch_dtype=torch_dtype,
        variant="fp16",
        local_files_only=True 
    ).to(device)

    # Performance Optimizations for P100
    pipe.enable_attention_slicing()
    
    # Correct way to handle the VAE without triggering the bias mismatch error
    # We move only the VAE to float32 if you encounter black images, 
    # but for P100, float16 is usually fine if we don't force upcast.
    
    print(f"Generating: {args.prompt}")
    start_time = time.time()
    
    with torch.inference_mode():
        image = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative,
            num_inference_steps=args.steps,
            guidance_scale=0.0, # Turbo works best at 0.0 or 1.0
            width=width,
            height=height
        ).images[0]
    
    elapsed = int(time.time() - start_time)
    
    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    filename = f"{timestamp}-{str(elapsed).zfill(5)}.png"
    save_path = os.path.join(OUTPUT_DIR, filename)

    image.save(save_path)
    print(f"--- Success ({elapsed}s) --- \nSaved: {save_path}")

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    
    print(f"--- VRAM Cleared ---")

if __name__ == "__main__":
    generate()
