#!/usr/bin/env python3
"""
Proper pipeline assembly for pruned SDXL models.
This creates a working pipeline by using the pruned model as a checkpoint with external components.
"""

import torch
import os
import json
from diffusers import StableDiffusionXLPipeline
from transformers import CLIPTextModel, CLIPTextModelWithProjection

def create_proper_pruned_pipeline(model_dir: str):
    """Create a proper pipeline using the pruned model as checkpoint."""
    
    print(f"=== Creating Proper Pruned Pipeline ===")
    print(f"Model directory: {model_dir}")
    
    # Load metadata
    metadata_path = os.path.join(model_dir, "metadata.json")
    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    
    config = metadata.get('pruning_config', {})
    print(f"Pruning strategy: {config.get('strategy', 'Unknown')}")
    
    # Load the pruned model file
    model_path = os.path.join(model_dir, "autismmixSDXL_autismmixDPO.safetensors")
    
    print(f"\n=== Loading External Components ===")
    
    # Load the required external components
    print("Loading text encoders...")
    text_encoder = CLIPTextModel.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", 
        subfolder="text_encoder"
    )
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", 
        subfolder="text_encoder_2"
    )
    
    print("Creating pipeline with external components...")
    
    try:
        # Create pipeline using the pruned model as checkpoint with external components
        pipeline = StableDiffusionXLPipeline.from_single_file(
            model_path,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            torch_dtype=torch.float32,
            use_safetensors=True,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        print("✅ Pipeline created successfully!")
        
        # Mark as pruned
        pipeline._pruned = True
        pipeline._pruning_config = config
        pipeline._pruning_metadata = metadata
        
        return pipeline, metadata
        
    except Exception as e:
        print(f"❌ Pipeline creation failed: {e}")
        raise

def test_proper_pipeline(pipeline, test_prompt: str = "A beautiful sunset over mountains"):
    """Test the proper pipeline."""
    
    print(f"\n=== Testing Proper Pipeline ===")
    print(f"Prompt: '{test_prompt}'")
    
    try:
        # Move to CPU for testing
        pipeline = pipeline.to("cpu")
        
        print("Generating image...")
        with torch.no_grad():
            image = pipeline(
                prompt=test_prompt,
                num_inference_steps=20,
                guidance_scale=7.5,
                height=512,
                width=512
            ).images[0]
        
        # Save the image
        output_path = "proper_pipeline_test.png"
        image.save(output_path)
        print(f"✅ Test image saved to: {output_path}")
        print(f"Image size: {image.size}")
        
        return True
        
    except Exception as e:
        print(f"❌ Pipeline test failed: {e}")
        return False

def main():
    """Main function."""
    
    # Find the most recent pruned model directory
    import glob
    pruned_dirs = glob.glob("output_hybrid_*")
    
    if not pruned_dirs:
        print("❌ No pruned model directories found!")
        return
    
    latest_dir = max(pruned_dirs, key=os.path.getctime)
    print(f"Using pruned model directory: {latest_dir}")
    
    try:
        # Create proper pipeline
        pipeline, metadata = create_proper_pruned_pipeline(latest_dir)
        
        # Test the pipeline
        success = test_proper_pipeline(pipeline)
        
        if success:
            print(f"\n✅ Proper pipeline assembly completed successfully!")
            
            # Print summary
            config = metadata.get('pruning_config', {})
            print(f"\n=== Pipeline Summary ===")
            print(f"Strategy: {config.get('strategy', 'Unknown')}")
            print(f"Text encoder sparsity: {config.get('text_encoder_sparsity', 'Unknown')}")
            print(f"Transformer sparsity: {config.get('transformer_sparsity', 'Unknown')}")
            print(f"VAE sparsity: {config.get('vae_sparsity', 'Unknown')}")
            print(f"Device: {next(pipeline.parameters()).device}")
            print(f"Data type: {next(pipeline.parameters()).dtype}")
            
            print(f"\n🎉 The pruned model is now ready for use!")
            print(f"You can generate images using: pipeline(prompt='your prompt here')")
            
        else:
            print(f"\n❌ Pipeline test failed!")
        
    except Exception as e:
        print(f"❌ Proper pipeline assembly failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
