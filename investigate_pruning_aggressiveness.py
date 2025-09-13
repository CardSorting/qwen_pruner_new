#!/usr/bin/env python3
"""
Investigate pruning aggressiveness and identify issues.
"""

import torch
import os
import json
from safetensors import safe_open
import numpy as np

def analyze_pruning_aggressiveness(model_dir: str):
    """Analyze how aggressive the pruning was and identify potential issues."""
    
    print(f"=== INVESTIGATING PRUNING AGGRESSIVENESS ===")
    print(f"Model directory: {model_dir}")
    
    # Load metadata and config
    metadata_path = os.path.join(model_dir, "metadata.json")
    config_path = os.path.join(model_dir, "pruning_config.json")
    
    metadata = {}
    config = {}
    
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    
    print(f"\n=== PRUNING CONFIGURATION ANALYSIS ===")
    
    # Analyze the configuration
    strategy = config.get('strategy', 'unknown')
    method = config.get('method', 'unknown')
    
    print(f"Strategy: {strategy}")
    print(f"Method: {method}")
    
    # Layer removal analysis
    text_encoder_removed = config.get('text_encoder_layers_to_remove', [])
    transformer_removed = config.get('transformer_layers_to_remove', [])
    attention_heads_removed = config.get('attention_heads_to_remove', {})
    
    print(f"\n=== STRUCTURAL PRUNING ANALYSIS ===")
    print(f"Text encoder layers removed: {text_encoder_removed}")
    print(f"Transformer layers removed: {transformer_removed}")
    print(f"Attention heads removed: {attention_heads_removed}")
    
    # Calculate removal percentages
    total_heads_removed = sum(len(heads) for heads in attention_heads_removed.values())
    print(f"Total attention heads removed: {total_heads_removed}")
    
    # Sparsity analysis
    text_sparsity = config.get('text_encoder_sparsity', 0)
    transformer_sparsity = config.get('transformer_sparsity', 0)
    vae_sparsity = config.get('vae_sparsity', 0)
    
    print(f"\n=== SPARSITY ANALYSIS ===")
    print(f"Text encoder sparsity: {text_sparsity:.1%}")
    print(f"Transformer sparsity: {transformer_sparsity:.1%}")
    print(f"VAE sparsity: {vae_sparsity:.1%}")
    
    # Quality thresholds
    max_quality_loss = config.get('max_quality_loss', 0)
    magnitude_threshold = config.get('magnitude_threshold', 0)
    
    print(f"\n=== QUALITY CONTROL ANALYSIS ===")
    print(f"Maximum quality loss allowed: {max_quality_loss:.1%}")
    print(f"Magnitude threshold: {magnitude_threshold}")
    
    # Load and analyze the pruned model
    model_path = os.path.join(model_dir, "autismmixSDXL_autismmixDPO.safetensors")
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return
    
    print(f"\n=== PRUNED MODEL ANALYSIS ===")
    
    # Load model tensors
    tensors = {}
    with safe_open(model_path, framework='pt', device='cpu') as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    
    print(f"Total tensors in pruned model: {len(tensors)}")
    
    # Analyze tensor sparsity
    analyze_tensor_sparsity(tensors)
    
    # Analyze component completeness
    analyze_component_completeness(tensors)
    
    # Check for potential issues
    check_potential_issues(config, tensors)
    
    return config, tensors, metadata

def analyze_tensor_sparsity(tensors: dict):
    """Analyze the actual sparsity of tensors in the pruned model."""
    
    print(f"\n=== ACTUAL TENSOR SPARSITY ANALYSIS ===")
    
    component_sparsities = {}
    
    for comp_type in ['attention_layers', 'text_encoder', 'transformer', 'vae']:
        comp_tensors = {k: v for k, v in tensors.items() if k.startswith(f'{comp_type}.')}
        
        if comp_tensors:
            total_params = 0
            zero_params = 0
            
            for tensor_name, tensor in comp_tensors.items():
                tensor_params = tensor.numel()
                zero_params_tensor = (tensor == 0).sum().item()
                
                total_params += tensor_params
                zero_params += zero_params_tensor
            
            actual_sparsity = zero_params / total_params if total_params > 0 else 0
            component_sparsities[comp_type] = actual_sparsity
            
            print(f"{comp_type}:")
            print(f"  Total parameters: {total_params:,}")
            print(f"  Zero parameters: {zero_params:,}")
            print(f"  Actual sparsity: {actual_sparsity:.1%}")
    
    return component_sparsities

def analyze_component_completeness(tensors: dict):
    """Analyze if components are complete enough for a working pipeline."""
    
    print(f"\n=== COMPONENT COMPLETENESS ANALYSIS ===")
    
    # Check attention layers
    attention_tensors = {k: v for k, v in tensors.items() if k.startswith('attention_layers.')}
    print(f"Attention layers: {len(attention_tensors)} tensors")
    
    if len(attention_tensors) > 0:
        # Check if we have enough attention layers
        layer_indices = set()
        for key in attention_tensors.keys():
            try:
                layer_idx = int(key.split('.')[1])
                layer_indices.add(layer_idx)
            except:
                pass
        
        print(f"  Layer indices found: {sorted(layer_indices)}")
        print(f"  Number of unique layers: {len(layer_indices)}")
        
        # Check if layers are consecutive or have gaps
        if layer_indices:
            min_layer = min(layer_indices)
            max_layer = max(layer_indices)
            expected_layers = set(range(min_layer, max_layer + 1))
            missing_layers = expected_layers - layer_indices
            
            if missing_layers:
                print(f"  ⚠️  Missing layer indices: {sorted(missing_layers)}")
            else:
                print(f"  ✅ No missing layer indices")
    
    # Check text encoder
    text_encoder_tensors = {k: v for k, v in tensors.items() if k.startswith('text_encoder.')}
    print(f"Text encoder: {len(text_encoder_tensors)} tensors")
    
    if len(text_encoder_tensors) > 0:
        # Analyze text encoder structure
        for key, tensor in text_encoder_tensors.items():
            print(f"  {key}: {list(tensor.shape)}")
    
    # Check transformer
    transformer_tensors = {k: v for k, v in tensors.items() if k.startswith('transformer.')}
    print(f"Transformer: {len(transformer_tensors)} tensors")
    
    # Check VAE
    vae_tensors = {k: v for k, v in tensors.items() if k.startswith('vae.')}
    print(f"VAE: {len(vae_tensors)} tensors")

def check_potential_issues(config: dict, tensors: dict):
    """Check for potential issues that could cause the pipeline to fail."""
    
    print(f"\n=== POTENTIAL ISSUES ANALYSIS ===")
    
    issues = []
    
    # Check 1: Too many layers removed
    text_encoder_removed = config.get('text_encoder_layers_to_remove', [])
    transformer_removed = config.get('transformer_layers_to_remove', [])
    
    if len(text_encoder_removed) > 2:
        issues.append(f"⚠️  Too many text encoder layers removed: {len(text_encoder_removed)}")
    
    if len(transformer_removed) > 2:
        issues.append(f"⚠️  Too many transformer layers removed: {len(transformer_removed)}")
    
    # Check 2: High sparsity levels
    text_sparsity = config.get('text_encoder_sparsity', 0)
    transformer_sparsity = config.get('transformer_sparsity', 0)
    vae_sparsity = config.get('vae_sparsity', 0)
    
    if text_sparsity > 0.2:
        issues.append(f"⚠️  High text encoder sparsity: {text_sparsity:.1%}")
    
    if transformer_sparsity > 0.25:
        issues.append(f"⚠️  High transformer sparsity: {transformer_sparsity:.1%}")
    
    if vae_sparsity > 0.1:
        issues.append(f"⚠️  High VAE sparsity: {vae_sparsity:.1%}")
    
    # Check 3: Missing critical components
    attention_tensors = {k: v for k, v in tensors.items() if k.startswith('attention_layers.')}
    text_encoder_tensors = {k: v for k, v in tensors.items() if k.startswith('text_encoder.')}
    transformer_tensors = {k: v for k, v in tensors.items() if k.startswith('transformer.')}
    vae_tensors = {k: v for k, v in tensors.items() if k.startswith('vae.')}
    
    if len(attention_tensors) < 10:
        issues.append(f"⚠️  Very few attention layers: {len(attention_tensors)}")
    
    if len(text_encoder_tensors) < 2:
        issues.append(f"⚠️  Very few text encoder tensors: {len(text_encoder_tensors)}")
    
    if len(transformer_tensors) < 2:
        issues.append(f"⚠️  Very few transformer tensors: {len(transformer_tensors)}")
    
    if len(vae_tensors) < 2:
        issues.append(f"⚠️  Very few VAE tensors: {len(vae_tensors)}")
    
    # Check 4: Magnitude threshold
    magnitude_threshold = config.get('magnitude_threshold', 0)
    if magnitude_threshold > 0.005:
        issues.append(f"⚠️  High magnitude threshold: {magnitude_threshold}")
    
    # Print issues
    if issues:
        print("Found potential issues:")
        for issue in issues:
            print(f"  {issue}")
    else:
        print("✅ No obvious issues found")
    
    return issues

def suggest_fixes(config: dict, issues: list):
    """Suggest fixes for the identified issues."""
    
    print(f"\n=== SUGGESTED FIXES ===")
    
    print("To reduce pruning aggressiveness, try these configurations:")
    
    # Conservative configuration
    print(f"\n1. CONSERVATIVE PRUNING:")
    print(f"   --text_encoder_sparsity 0.1")
    print(f"   --transformer_sparsity 0.15") 
    print(f"   --vae_sparsity 0.05")
    print(f"   --text_encoder_layers 1  # Remove only 1 layer")
    print(f"   --transformer_layers 1   # Remove only 1 layer")
    print(f"   --magnitude_threshold 0.005")
    
    # Balanced configuration
    print(f"\n2. BALANCED PRUNING:")
    print(f"   --text_encoder_sparsity 0.15")
    print(f"   --transformer_sparsity 0.2")
    print(f"   --vae_sparsity 0.08")
    print(f"   --text_encoder_layers 2")
    print(f"   --transformer_layers 2")
    print(f"   --magnitude_threshold 0.003")
    
    # Progressive pruning
    print(f"\n3. PROGRESSIVE PRUNING:")
    print(f"   --preset conservative")
    print(f"   --progressive_steps 3")
    print(f"   --evaluation_interval 1")
    print(f"   --adaptive_pruning")
    
    print(f"\n4. ALTERNATIVE PRESETS:")
    print(f"   --preset balanced")
    print(f"   --preset memory_optimized")
    print(f"   --preset progressive")

def main():
    """Main investigation function."""
    
    # Find the most recent pruned model directory
    import glob
    pruned_dirs = glob.glob("output_hybrid_*")
    
    if not pruned_dirs:
        print("❌ No pruned model directories found!")
        return
    
    latest_dir = max(pruned_dirs, key=os.path.getctime)
    print(f"Using pruned model directory: {latest_dir}")
    
    try:
        # Analyze pruning aggressiveness
        config, tensors, metadata = analyze_pruning_aggressiveness(latest_dir)
        
        # Check for issues
        issues = check_potential_issues(config, tensors)
        
        # Suggest fixes
        suggest_fixes(config, issues)
        
        print(f"\n=== INVESTIGATION SUMMARY ===")
        print(f"✅ Investigation completed")
        print(f"Found {len(issues)} potential issues")
        print(f"Generated recommendations for less aggressive pruning")
        
    except Exception as e:
        print(f"❌ Investigation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
