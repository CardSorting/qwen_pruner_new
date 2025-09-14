#!/usr/bin/env python3
"""
Generate an image using the pruned SDXL model
"""

import torch
import os
import time
from PIL import Image

def generate_image_with_pruned_model(model_path: str, prompt: str, output_path: str = "generated_image.png"):
    """Generate an image using the pruned SDXL model."""
    print(f"🎨 Generating image with pruned model...")
    print(f"📝 Prompt: {prompt}")
    print(f"💾 Output: {output_path}")
    
    try:
        # Import diffusers
        from diffusers import StableDiffusionXLPipeline
        
        print("🔄 Loading pruned model with diffusers...")
        start_time = time.time()
        
        # Load the pipeline with the pruned model
        pipe = StableDiffusionXLPipeline.from_single_file(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            use_safetensors=True,
            safety_checker=None,  # Disable safety checker for faster loading
            requires_safety_checker=False
        )
        
        load_time = time.time() - start_time
        print(f"✅ Model loaded successfully in {load_time:.2f} seconds")
        
        # Move to appropriate device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipe = pipe.to(device)
        print(f"🖥️  Using device: {device}")
        
        # Enable memory efficient attention if available
        if hasattr(pipe, 'enable_memory_efficient_attention'):
            pipe.enable_memory_efficient_attention()
            print("⚡ Memory efficient attention enabled")
        
        # Generate image
        print("🎨 Generating image...")
        generation_start = time.time()
        
        # Generate with optimized settings
        image = pipe(
            prompt=prompt,
            negative_prompt="blurry, low quality, distorted, ugly, bad anatomy, bad proportions",
            num_inference_steps=25,  # Good balance of quality and speed
            guidance_scale=7.5,      # Standard guidance scale
            width=1024,              # SDXL standard resolution
            height=1024,
            generator=torch.Generator(device=device).manual_seed(42)  # Reproducible results
        ).images[0]
        
        generation_time = time.time() - generation_start
        print(f"✅ Image generated successfully in {generation_time:.2f} seconds")
        
        # Save the image
        image.save(output_path)
        print(f"💾 Image saved to: {output_path}")
        
        # Print model info
        print("\n📊 Generation Info:")
        print(f"  - Model: Pruned SDXL")
        print(f"  - Device: {device}")
        print(f"  - Steps: 25")
        print(f"  - Resolution: 1024x1024")
        print(f"  - Total time: {load_time + generation_time:.2f} seconds")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Make sure diffusers is installed: pip install diffusers")
        return False
    except Exception as e:
        print(f"❌ Error generating image: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return False

def main():
    """Main function."""
    model_path = "/Users/bozoegg/Desktop/qwen_pruner_new/output/pruned_model/model.safetensors"
    
    # Test prompts
    prompts = [
        "a beautiful landscape with mountains and a crystal clear lake, golden hour lighting, high quality, detailed, photorealistic",
        "a futuristic cityscape at night with neon lights, cyberpunk style, high quality, detailed",
        "a cute robot playing with a cat in a garden, anime style, colorful, high quality"
    ]
    
    print("🚀 Starting image generation with pruned SDXL model...")
    print("=" * 70)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return 1
    
    # Generate images for each prompt
    for i, prompt in enumerate(prompts, 1):
        print(f"\n🎨 Generating image {i}/{len(prompts)}")
        print("-" * 50)
        
        output_path = f"pruned_model_generated_{i}.png"
        success = generate_image_with_pruned_model(model_path, prompt, output_path)
        
        if success:
            print(f"✅ Image {i} generated successfully!")
        else:
            print(f"❌ Failed to generate image {i}")
            return 1
    
    print("\n" + "=" * 70)
    print("🎉 All images generated successfully!")
    print("📁 Check the generated PNG files in the current directory")
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
