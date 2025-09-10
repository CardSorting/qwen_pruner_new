#!/usr/bin/env python3
"""
Test script to verify component detection in Qwen-Image models.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from unified_pruner import UnifiedPruner
from model_analyzer import ModelAnalyzer
import torch
import torch.nn as nn

class MockQwenImageModel(nn.Module):
    """Mock Qwen-Image model to test component detection."""
    
    def __init__(self):
        super().__init__()
        # Create mock components that match Qwen-Image structure
        self.language_model = nn.Linear(1000, 1000)  # Mock text encoder
        self.visual = nn.Linear(2000, 2000)  # Mock transformer/visual
        self.vae = nn.Linear(500, 500)  # Mock VAE
        
        # Add some nested structure
        self.language_model.embed_tokens = nn.Embedding(1000, 1000)
        self.language_model.layers = nn.ModuleList([nn.Linear(1000, 1000) for _ in range(4)])
        
        self.visual.blocks = nn.ModuleList([nn.Linear(2000, 2000) for _ in range(6)])
        self.visual.patch_embed = nn.Linear(2000, 2000)

class MockDiffusionPipeline(nn.Module):
    """Mock diffusion pipeline to test component detection."""
    
    def __init__(self):
        super().__init__()
        # Create separate components as they would be in a diffusion pipeline
        self.text_encoder = nn.Linear(1000, 1000)
        self.transformer = nn.Linear(2000, 2000)
        self.vae = nn.Linear(500, 500)
        
        # Add components attribute (like diffusers pipelines have)
        self.components = {
            'text_encoder': self.text_encoder,
            'transformer': self.transformer,
            'vae': self.vae
        }
        
        # Add some nested structure
        self.text_encoder.embed_tokens = nn.Embedding(1000, 1000)
        self.text_encoder.layers = nn.ModuleList([nn.Linear(1000, 1000) for _ in range(4)])
        
        self.transformer.blocks = nn.ModuleList([nn.Linear(2000, 2000) for _ in range(6)])
        self.transformer.patch_embed = nn.Linear(2000, 2000)

def test_component_detection():
    """Test component detection with mock models."""
    print("Testing component detection with mock models...")
    
    # Create pruner and analyzer
    pruner = UnifiedPruner()
    analyzer = ModelAnalyzer()
    
    # Test 1: Mock Qwen-Image Model (with language_model and visual)
    print("\n=== Test 1: Mock Qwen-Image Model ===")
    model1 = MockQwenImageModel()
    
    # Test text_encoder detection
    text_encoder = pruner._find_component_with_mapping(model1, 'text_encoder')
    if text_encoder is not None:
        print(f"✅ text_encoder found: {type(text_encoder).__name__}")
    else:
        print("❌ text_encoder not found")
    
    # Test transformer detection
    transformer = pruner._find_component_with_mapping(model1, 'transformer')
    if transformer is not None:
        print(f"✅ transformer found: {type(transformer).__name__}")
    else:
        print("❌ transformer not found")
    
    # Test VAE detection
    vae = pruner._find_component_with_mapping(model1, 'vae')
    if vae is not None:
        print(f"✅ vae found: {type(vae).__name__}")
    else:
        print("❌ vae not found")
    
    # Test 2: Mock Diffusion Pipeline (with components attribute)
    print("\n=== Test 2: Mock Diffusion Pipeline ===")
    model2 = MockDiffusionPipeline()
    
    # Test text_encoder detection
    text_encoder2 = pruner._find_component_with_mapping(model2, 'text_encoder')
    if text_encoder2 is not None:
        print(f"✅ text_encoder found: {type(text_encoder2).__name__}")
    else:
        print("❌ text_encoder not found")
    
    # Test transformer detection
    transformer2 = pruner._find_component_with_mapping(model2, 'transformer')
    if transformer2 is not None:
        print(f"✅ transformer found: {type(transformer2).__name__}")
    else:
        print("❌ transformer not found")
    
    # Test VAE detection
    vae2 = pruner._find_component_with_mapping(model2, 'vae')
    if vae2 is not None:
        print(f"✅ vae found: {type(vae2).__name__}")
    else:
        print("❌ vae not found")
    
    # Test analyzer component finding
    print("\n=== Testing Analyzer Component Detection ===")
    
    text_encoder_analyzer = analyzer._find_component(model2, ['text_encoder', 'text_model', 'encoder', 'language_model'])
    if text_encoder_analyzer is not None:
        print(f"✅ Analyzer found text_encoder: {type(text_encoder_analyzer).__name__}")
    else:
        print("❌ Analyzer did not find text_encoder")
    
    transformer_analyzer = analyzer._find_component(model2, ['transformer', 'unet', 'diffusion_model', 'visual'])
    if transformer_analyzer is not None:
        print(f"✅ Analyzer found transformer: {type(transformer_analyzer).__name__}")
    else:
        print("❌ Analyzer did not find transformer")
    
    # Test model analysis
    print("\n=== Testing Model Analysis ===")
    try:
        analysis = analyzer.analyze(model2)
        print(f"✅ Model analysis completed")
        print(f"   Text encoder found: {analysis.text_encoder.get('found', False)}")
        print(f"   Transformer found: {analysis.transformer.get('found', False)}")
        print(f"   VAE found: {analysis.vae.get('found', False)}")
    except Exception as e:
        print(f"❌ Model analysis failed: {e}")
    
    # Test pruning component detection
    print("\n=== Testing Pruning Component Detection ===")
    
    # Test pruning text_encoder
    try:
        pruner._prune_component(model2, 'text_encoder', 0.1, pruner.PruningMethod.MAGNITUDE)
        print("✅ text_encoder pruning test passed")
    except Exception as e:
        print(f"❌ text_encoder pruning test failed: {e}")
    
    # Test pruning transformer
    try:
        pruner._prune_component(model2, 'transformer', 0.1, pruner.PruningMethod.MAGNITUDE)
        print("✅ transformer pruning test passed")
    except Exception as e:
        print(f"❌ transformer pruning test failed: {e}")

if __name__ == "__main__":
    test_component_detection()
