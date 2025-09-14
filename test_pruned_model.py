#!/usr/bin/env python3
"""
Test script for the pruned SDXL model with diffusers
"""

import torch
from diffusers import StableDiffusionXLPipeline
import time
import os

def test_pruned_model(model_path: str):
    """Test the pruned model with diffusers."""
    print(f"🧪 Testing pruned model: {model_path}")
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return False
    
    # Get file size
    file_size = os.path.getsize(model_path) / (1024**3)  # GB
    print(f"📁 Model file size: {file_size:.2f} GB")
    
    try:
        print("🔄 Loading pruned model with diffusers...")
        start_time = time.time()
        
        # Load the pipeline with the pruned model
        # Note: We need to load it as a checkpoint since it's a single .safetensors file
        pipe = StableDiffusionXLPipeline.from_single_file(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            use_safetensors=True
        )
        
        load_time = time.time() - start_time
        print(f"✅ Model loaded successfully in {load_time:.2f} seconds")
        
        # Move to appropriate device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipe = pipe.to(device)
        print(f"🖥️  Using device: {device}")
        
        # Test with a simple prompt
        print("🎨 Generating test image...")
        prompt = "a beautiful landscape with mountains and a lake, high quality, detailed"
        
        generation_start = time.time()
        
        # Generate image
        image = pipe(
            prompt=prompt,
            num_inference_steps=20,  # Reduced for faster testing
            guidance_scale=7.5,
            width=1024,
            height=1024
        ).images[0]
        
        generation_time = time.time() - generation_start
        print(f"✅ Image generated successfully in {generation_time:.2f} seconds")
        
        # Save the test image
        output_path = "test_pruned_output.png"
        image.save(output_path)
        print(f"💾 Test image saved to: {output_path}")
        
        # Print model info
        print("\n📊 Model Information:")
        print(f"  - Total parameters: {sum(p.numel() for p in pipe.unet.parameters()):,}")
        print(f"  - Model dtype: {pipe.unet.dtype}")
        print(f"  - Device: {next(pipe.unet.parameters()).device}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing pruned model: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return False

def main():
    """Main test function."""
    model_path = "/Users/bozoegg/Desktop/qwen_pruner_new/output/pruned_model/model.safetensors"
    
    print("🚀 Starting pruned model test...")
    print("=" * 50)
    
    success = test_pruned_model(model_path)
    
    print("=" * 50)
    if success:
        print("🎉 Pruned model test completed successfully!")
    else:
        print("💥 Pruned model test failed!")
    
    return 0 if success else 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
