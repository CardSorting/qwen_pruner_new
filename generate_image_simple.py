#!/usr/bin/env python3
"""
Simple image generation script for the pruned SDXL model
Run this in an environment where diffusers is properly installed
"""

import torch
import os
from PIL import Image

def generate_image():
    """Generate an image using the pruned SDXL model."""
    
    # Model path
    model_path = "/Users/bozoegg/Desktop/qwen_pruner_new/output/pruned_model/model.safetensors"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return False
    
    try:
        # Import diffusers
        from diffusers import StableDiffusionXLPipeline
        
        print("🔄 Loading pruned SDXL model...")
        
        # Load the pipeline
        pipe = StableDiffusionXLPipeline.from_single_file(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            use_safetensors=True,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        # Move to device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipe = pipe.to(device)
        print(f"✅ Model loaded on {device}")
        
        # Generate image
        print("🎨 Generating image...")
        
        prompt = "a beautiful landscape with mountains and a crystal clear lake, golden hour lighting, high quality, detailed, photorealistic"
        
        image = pipe(
            prompt=prompt,
            negative_prompt="blurry, low quality, distorted, ugly",
            num_inference_steps=25,
            guidance_scale=7.5,
            width=1024,
            height=1024,
            generator=torch.Generator(device=device).manual_seed(42)
        ).images[0]
        
        # Save image
        output_path = "pruned_sdxl_generated.png"
        image.save(output_path)
        print(f"✅ Image saved to: {output_path}")
        
        return True
        
    except ImportError:
        print("❌ diffusers not installed. Install with: pip install diffusers")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Generating image with pruned SDXL model...")
    success = generate_image()
    if success:
        print("🎉 Image generation completed!")
    else:
        print("💥 Image generation failed!")
