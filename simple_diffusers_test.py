#!/usr/bin/env python3
"""
Simple diffusers test for pruned models using the correct API.
"""

import torch
from diffusers import StableDiffusionXLPipeline
from transformers import CLIPTextModel, CLIPTextModelWithProjection
import os

def test_pruned_model(model_path):
    """Test if the pruned model can be loaded and used for generation."""
    print(f"Testing model: {model_path}")
    
    try:
        # Load the pipeline using the correct method for diffusers 0.35.1
        print("Loading pipeline...")
        
        # Load text encoders separately since they might be missing from pruned model
        print("Loading text encoders...")
        text_encoder = CLIPTextModel.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", subfolder="text_encoder")
        text_encoder_2 = CLIPTextModelWithProjection.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", subfolder="text_encoder_2")
        
        pipe = StableDiffusionXLPipeline.from_single_file(
            model_path,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            torch_dtype=torch.float32,
            use_safetensors=True
        )
        print("✅ Pipeline loaded successfully!")
        
        # Move to CPU for testing
        pipe = pipe.to("cpu")
        
        # Test generation
        print("Testing generation...")
        prompt = "A beautiful sunset over mountains"
        
        with torch.no_grad():
            image = pipe(
                prompt=prompt,
                num_inference_steps=1,  # Fast test
                guidance_scale=7.5,
                height=512,
                width=512
            ).images[0]
        
        print("✅ Generation successful!")
        print(f"Image size: {image.size}")
        
        # Save test image
        output_path = "test_output.png"
        image.save(output_path)
        print(f"✅ Test image saved to: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    print("=== Testing Pruned Model ===")
    # Find the most recent pruned model
    import glob
    pruned_dirs = glob.glob("output_hybrid_*")
    if pruned_dirs:
        latest_dir = max(pruned_dirs, key=os.path.getctime)
        pruned_model_path = os.path.join(latest_dir, "autismmixSDXL_autismmixDPO.safetensors")
        print(f"Found pruned model: {pruned_model_path}")
        
        pruned_success = test_pruned_model(pruned_model_path)
        
        print(f"\n=== Results ===")
        print(f"Pruned model test: {'✅ PASSED' if pruned_success else '❌ FAILED'}")
    else:
        print("No pruned model directories found")
