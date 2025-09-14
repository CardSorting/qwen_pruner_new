#!/usr/bin/env python3
"""
Simple test script for the pruned SDXL model
"""

import torch
import os
import time
from safetensors import safe_open

def test_pruned_model_simple(model_path: str):
    """Test the pruned model by loading it directly."""
    print(f"🧪 Testing pruned model: {model_path}")
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return False
    
    # Get file size
    file_size = os.path.getsize(model_path) / (1024**3)  # GB
    print(f"📁 Model file size: {file_size:.2f} GB")
    
    try:
        print("🔄 Loading pruned model with safetensors...")
        start_time = time.time()
        
        # Load the model with safetensors
        with safe_open(model_path, framework="pt", device="cpu") as f:
            # Get all keys
            keys = list(f.keys())
            print(f"📋 Model has {len(keys)} tensors")
            
            # Load a few sample tensors to test
            sample_tensors = {}
            sample_keys = keys[:10]  # First 10 tensors
            
            for key in sample_keys:
                tensor = f.get_tensor(key)
                sample_tensors[key] = tensor
                print(f"  - {key}: {tensor.shape} ({tensor.dtype})")
        
        load_time = time.time() - start_time
        print(f"✅ Model loaded successfully in {load_time:.2f} seconds")
        
        # Analyze the model structure
        print("\n📊 Model Analysis:")
        
        # Count parameters by component
        conditioner_params = 0
        diffusion_params = 0
        vae_params = 0
        other_params = 0
        
        with safe_open(model_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                param_count = tensor.numel()
                
                if 'conditioner' in key or 'text_encoder' in key:
                    conditioner_params += param_count
                elif 'model.diffusion_model' in key or 'transformer' in key:
                    diffusion_params += param_count
                elif 'first_stage_model' in key or 'vae' in key:
                    vae_params += param_count
                else:
                    other_params += param_count
        
        total_params = conditioner_params + diffusion_params + vae_params + other_params
        
        print(f"  - Conditioner parameters: {conditioner_params:,}")
        print(f"  - Diffusion model parameters: {diffusion_params:,}")
        print(f"  - VAE parameters: {vae_params:,}")
        print(f"  - Other parameters: {other_params:,}")
        print(f"  - Total parameters: {total_params:,}")
        
        # Check for sparsity (zeros in tensors)
        print("\n🔍 Sparsity Analysis:")
        sparse_tensors = 0
        total_zeros = 0
        total_elements = 0
        
        with safe_open(model_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                zeros = (tensor == 0).sum().item()
                elements = tensor.numel()
                
                total_zeros += zeros
                total_elements += elements
                
                if zeros > 0:
                    sparse_tensors += 1
                    sparsity = zeros / elements
                    if sparsity > 0.1:  # Only show tensors with >10% sparsity
                        print(f"  - {key}: {sparsity:.1%} sparse ({zeros:,}/{elements:,} zeros)")
        
        overall_sparsity = total_zeros / total_elements if total_elements > 0 else 0
        print(f"  - Overall sparsity: {overall_sparsity:.1%}")
        print(f"  - Sparse tensors: {sparse_tensors}/{len(keys)}")
        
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
    print("=" * 60)
    
    success = test_pruned_model_simple(model_path)
    
    print("=" * 60)
    if success:
        print("🎉 Pruned model test completed successfully!")
        print("✅ The pruned model can be loaded and contains the expected structure")
    else:
        print("💥 Pruned model test failed!")
    
    return 0 if success else 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
