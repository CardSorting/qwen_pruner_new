#!/usr/bin/env python3
"""
Analyze the pruned model structure and contents.
"""

import torch
from safetensors import safe_open
import os
import json

def analyze_model(model_path):
    """Analyze the structure and contents of a model file."""
    print(f"=== Analyzing Model: {model_path} ===")
    print(f"File exists: {os.path.exists(model_path)}")
    if not os.path.exists(model_path):
        return
    
    file_size_mb = os.path.getsize(model_path) / (1024*1024)
    print(f"File size: {file_size_mb:.2f} MB")
    
    print("\n=== Model Contents ===")
    with safe_open(model_path, framework='pt', device='cpu') as f:
        keys = list(f.keys())
        print(f"Total tensors: {len(keys)}")
        
        # Group tensors by component
        components = {}
        for key in keys:
            if '.' in key:
                component = key.split('.')[0]
                if component not in components:
                    components[component] = []
                components[component].append(key)
            else:
                if 'root' not in components:
                    components['root'] = []
                components['root'].append(key)
        
        print(f"\nComponents found: {len(components)}")
        for component, tensor_keys in components.items():
            print(f"  {component}: {len(tensor_keys)} tensors")
            if len(tensor_keys) <= 5:
                for key in tensor_keys:
                    print(f"    - {key}")
            else:
                print(f"    - {tensor_keys[0]} (first)")
                print(f"    - {tensor_keys[-1]} (last)")
                print(f"    - ... and {len(tensor_keys)-2} more")
        
        # Check for specific SDXL components
        print(f"\n=== SDXL Component Analysis ===")
        sdxl_components = {
            'text_encoder': any('text_encoder' in k.lower() for k in keys),
            'unet': any('unet' in k.lower() or 'transformer' in k.lower() for k in keys),
            'vae': any('vae' in k.lower() for k in keys),
            'attention': any('attention' in k.lower() for k in keys),
            'transformer': any('transformer' in k.lower() for k in keys),
            'encoder': any('encoder' in k.lower() for k in keys),
            'decoder': any('decoder' in k.lower() for k in keys)
        }
        
        for component, present in sdxl_components.items():
            status = "✅ PRESENT" if present else "❌ MISSING"
            print(f"  {component}: {status}")
        
        # Sample tensor shapes
        print(f"\n=== Sample Tensor Shapes ===")
        sample_count = min(5, len(keys))
        for i in range(sample_count):
            key = keys[i]
            tensor = f.get_tensor(key)
            print(f"  {key}: {list(tensor.shape)} ({tensor.dtype})")

if __name__ == "__main__":
    # Find the most recent pruned model
    import glob
    pruned_dirs = glob.glob("output_hybrid_*")
    if pruned_dirs:
        latest_dir = max(pruned_dirs, key=os.path.getctime)
        model_path = os.path.join(latest_dir, "autismmixSDXL_autismmixDPO.safetensors")
        analyze_model(model_path)
        
        # Also check metadata
        metadata_path = os.path.join(latest_dir, "metadata.json")
        if os.path.exists(metadata_path):
            print(f"\n=== Metadata ===")
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                print(f"Pruning applied: {metadata.get('pruning_applied', 'Unknown')}")
                print(f"Total parameters: {metadata.get('model_info', {}).get('total_parameters', 'Unknown')}")
                
                config = metadata.get('pruning_config', {})
                print(f"Strategy: {config.get('strategy', 'Unknown')}")
                print(f"Text encoder sparsity: {config.get('text_encoder_sparsity', 'Unknown')}")
                print(f"Transformer sparsity: {config.get('transformer_sparsity', 'Unknown')}")
                print(f"VAE sparsity: {config.get('vae_sparsity', 'Unknown')}")
    else:
        print("No pruned model directories found")
