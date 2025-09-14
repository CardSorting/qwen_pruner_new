#!/usr/bin/env python3
"""
Quick test to verify the pruned model loads correctly with diffusers
"""

import torch
import os

def quick_test():
    """Quick test of the pruned model loading."""
    model_path = "/Users/bozoegg/Desktop/qwen_pruner_new/output/pruned_model/model.safetensors"
    
    print("🧪 Quick test of pruned SDXL model with diffusers...")
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return False
    
    try:
        from diffusers import StableDiffusionXLPipeline
        
        print("🔄 Loading pruned model...")
        
        # Load the pipeline (this will take a moment)
        pipe = StableDiffusionXLPipeline.from_single_file(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            use_safetensors=True,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        print("✅ Model loaded successfully!")
        print(f"📊 Model components:")
        print(f"  - UNet: {type(pipe.unet).__name__}")
        print(f"  - VAE: {type(pipe.vae).__name__}")
        print(f"  - Text Encoder: {type(pipe.text_encoder).__name__}")
        print(f"  - Text Encoder 2: {type(pipe.text_encoder_2).__name__}")
        
        # Check device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🖥️  Device: {device}")
        
        print("\n🎉 SUCCESS! The pruned model is ready for image generation!")
        print("\n📝 To generate an image, run:")
        print("   python generate_image_simple.py")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    quick_test()
