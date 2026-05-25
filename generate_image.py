import os
from diffusers import StableDiffusionPipeline
import torch
from PIL import Image

# --- Configuration ---
OUTPUT_DIR = "/home/nui/llmaCPP_imagegen"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "generated_testimage.png")
MODEL_ID = "runwayml/stable-diffusion-v1-5"

def generate_image():
    print("--- Starting Image Generation Script ---")

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Use float16 to save VRAM and speed up the P100
        torch_dtype = torch.float16 if device == "cuda" else torch.float32

        print(f'Using device: {device} with {torch_dtype}')

        # Load with float16 precision
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID, 
            torch_dtype=torch_dtype,
            variant="fp16" # Loads the smaller weights if available
        ).to(device)

        # Optimization for the P100
        if device == "cuda":
            # This is essential for 16GB cards to keep overhead low
            pipe.enable_attention_slicing() 
            # If you have xformers installed, you can use:
            # pipe.enable_xformers_memory_efficient_attention()

        prompt = "A wide-angle cinematic shot of a minimalist workspace. On a dark walnut desk sits a steaming cup of black coffee on the left, a sleek silver laptop in the center, and a small translucent glass vase with a single red tulip on the right. Outside the large window, a rainy neon-lit cyberpunk city is visible."
        negative_prompt = "blurry, deformed, low quality, watermark, text, artifacts"

        print(f'Generating image for prompt: "{prompt}"')
        # Generate the image
        image = pipe(prompt=prompt, negative_prompt=negative_prompt).images[0]
        
        # Save the image to the defined path
        image.save(OUTPUT_PATH)
        print("\n--- Success ---")
        print(f"Image successfully generated and saved to: {OUTPUT_PATH}")
        return f"MEDIA:{OUTPUT_PATH}"

    except Exception as e:
        print(f"\n--- FATAL ERROR during generation ---\n{e}")
        return None

if __name__ == "__main__":
    media_path = generate_image()
    if media_path:
        print("\\nFINAL_MEDIA:" + media_path)
