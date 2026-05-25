import os
import time
import argparse
import torch
from datetime import datetime
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
# We use the Transformers version of the config for the T5 encoder
from transformers import T5EncoderModel, T5Tokenizer, BitsAndBytesConfig
from PIL import Image

# Config
QUANT_MODEL = "city96/FLUX.1-schnell-gguf"
BASE_MODEL = "black-forest-labs/FLUX.1-schnell"
# Go back to the XXL version to fix the 'mat1 and mat2' error
T5_MODEL = "city96/t5-v1_1-xxl-encoder-bf16"
OUTPUT_DIR = "./output"

def get_args():
    parser = argparse.ArgumentParser(description="FLUX GGUF Generator")
    parser.add_argument("-p", "--prompt", type=str, required=True)
    parser.add_argument("-r", "--resolution", type=str, default="1024x768")
    return parser.parse_args()

def generate():
    args = get_args()
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

    print(f"--- Loading FLUX GGUF + 4-Bit T5 (Coexistence Mode) ---")

    # 1. Load the transformer (Q4 GGUF)
    transformer = FluxTransformer2DModel.from_single_file(
        "https://huggingface.co/city96/FLUX.1-schnell-gguf/blob/main/flux1-schnell-Q4_K_S.gguf",
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )

    # 2. THE FIX: Load T5-XXL in 4-bit to match FLUX's 4096-dim requirement
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4"
    )
    
    text_encoder_2 = T5EncoderModel.from_pretrained(
        T5_MODEL,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_safetensors=True # Force the safer, sharded format
    )
    
    tokenizer_2 = T5Tokenizer.from_pretrained(T5_MODEL)

    # 3. Build the pipeline
    pipe = FluxPipeline.from_pretrained(
        BASE_MODEL,
        transformer=transformer,
        text_encoder_2=text_encoder_2,
        tokenizer_2=tokenizer_2,
        torch_dtype=torch.bfloat16
    )

    # 4. Final VRAM squeezing
    pipe.enable_model_cpu_offload() # This will swap Hermes and Flux out of VRAM
    pipe.vae.enable_tiling()
    pipe.enable_attention_slicing()

    print(f"Generating: {args.prompt}")
    start_time = time.time()

    with torch.inference_mode():
        torch.cuda.empty_cache()
        image = pipe(
            prompt=args.prompt,
            num_inference_steps=4,
            guidance_scale=0.0,
            width=int(args.resolution.split('x')[0]),
            height=int(args.resolution.split('x')[1]),
            max_sequence_length=128 # Keep this low for VRAM coexistence
        ).images[0]

    elapsed = int(time.time() - start_time)
    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    filename = f"FLUX-{timestamp}-{str(elapsed).zfill(5)}.png"
    save_path = os.path.join(OUTPUT_DIR, filename)
    image.save(save_path)

    print(f"--- Success ({elapsed}s) ---\nSaved: {save_path}")

if __name__ == "__main__":
    generate()
