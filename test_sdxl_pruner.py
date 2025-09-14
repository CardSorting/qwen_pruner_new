#!/usr/bin/env python3
"""
Test script for SDXL Pruner
===========================

Simple test to verify the SDXL pruner works correctly.
"""

import os
import sys
import torch
from sdxl_pruner import SDXLPruner
from sdxl_config import create_sdxl_presets, get_sdxl_preset_descriptions
from logger import setup_logger, get_logger


def test_sdxl_pruner():
    """Test the SDXL pruner with dummy data."""
    print("🧪 Testing SDXL Pruner...")
    
    # Setup logging
    setup_logger()
    logger = get_logger()
    
    # Create a dummy SDXL model for testing
    dummy_model_path = "dummy_sdxl_model"
    
    try:
        # Create dummy model wrapper
        class DummySDXLModel:
            def __init__(self):
                # Create dummy state dict with proper SDXL structure
                self._original_state_dict = {
                    # Conditioner/Text Encoder components
                    'conditioner.embedders.0.weight': torch.randn(768, 512),
                    'conditioner.embedders.0.bias': torch.randn(768),
                    'conditioner.embedders.1.weight': torch.randn(512, 256),
                    'text_encoder.embeddings.weight': torch.randn(49408, 768),
                    'text_encoder.embeddings.position_embeddings.weight': torch.randn(77, 768),
                    
                    # Diffusion Model components
                    'model.diffusion_model.input_blocks.0.weight': torch.randn(320, 4, 3, 3),
                    'model.diffusion_model.middle_block.0.weight': torch.randn(1280, 1280, 3, 3),
                    'model.diffusion_model.output_blocks.0.weight': torch.randn(320, 1280, 3, 3),
                    'model.diffusion_model.out.0.weight': torch.randn(4, 320, 3, 3),
                    
                    # VAE components
                    'first_stage_model.encoder.conv_in.weight': torch.randn(128, 3, 3, 3),
                    'first_stage_model.decoder.conv_out.weight': torch.randn(3, 128, 3, 3),
                    'vae.encoder.conv_in.weight': torch.randn(128, 3, 3, 3),
                    'vae.decoder.conv_out.weight': torch.randn(3, 128, 3, 3),
                }
            
            def state_dict(self):
                return self._original_state_dict
        
        # Save dummy model
        dummy_model = DummySDXLModel()
        torch.save(dummy_model._original_state_dict, f"{dummy_model_path}.pth")
        
        # Initialize pruner
        pruner = SDXLPruner(dummy_model_path + ".pth", force_cpu=True)
        
        # Test model analysis
        print("\n📊 Testing model analysis...")
        try:
            analysis = pruner.analyze_model(dummy_model_path + ".pth")
            print(f"✅ Analysis successful!")
            print(f"   Total Parameters: {analysis.total_parameters:,}")
            print(f"   Memory Usage: {analysis.memory_usage.get('estimated_gb', 0):.2f} GB")
            print(f"   Recommended Sparsity:")
            for component, sparsity in analysis.recommended_sparsity.items():
                print(f"     • {component}: {sparsity*100:.1f}%")
        except Exception as e:
            print(f"❌ Analysis failed: {e}")
            return False
        
        # Test pruning with different presets
        presets = create_sdxl_presets()
        test_presets = ['sdxl_conservative', 'sdxl_balanced', 'sdxl_quality']
        
        for preset_name in test_presets:
            if preset_name not in presets:
                continue
                
            print(f"\n🔧 Testing pruning with preset: {preset_name}")
            config = presets[preset_name]
            
            # Test pruning
            result = pruner.prune_model(
                config=config,
                output_path=f"test_output_{preset_name}",
                use_dummy_model=True,
                use_unique_names=True
            )
            
            if result.success:
                print(f"✅ Pruning successful with {preset_name}!")
                print(f"   Compression Ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
                print(f"   Sparsity Achieved: {result.metrics.get('sparsity_achieved', 0.0)*100:.1f}%")
                print(f"   Pipeline Completed: {result.metrics.get('pipeline_completed', False)}")
            else:
                print(f"❌ Pruning failed with {preset_name}: {result.error_message}")
                return False
        
        print(f"\n🎉 All tests passed! SDXL pruner is working correctly.")
        return True
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        return False
    
    finally:
        # Cleanup dummy files
        try:
            if os.path.exists(f"{dummy_model_path}.pth"):
                os.remove(f"{dummy_model_path}.pth")
            for preset_name in ['sdxl_conservative', 'sdxl_balanced', 'sdxl_quality']:
                test_output = f"test_output_{preset_name}"
                if os.path.exists(test_output):
                    import shutil
                    shutil.rmtree(test_output)
        except:
            pass


def test_config_validation():
    """Test SDXL configuration validation."""
    print("\n🔍 Testing configuration validation...")
    
    from sdxl_config import validate_sdxl_config, create_sdxl_presets
    
    presets = create_sdxl_presets()
    
    for preset_name, config in presets.items():
        issues = validate_sdxl_config(config)
        if issues:
            print(f"⚠️  {preset_name} has issues: {issues}")
        else:
            print(f"✅ {preset_name} configuration is valid")


def test_preset_listing():
    """Test preset listing functionality."""
    print("\n📋 Testing preset listing...")
    
    presets = create_sdxl_presets()
    descriptions = get_sdxl_preset_descriptions()
    
    print("Available SDXL presets:")
    for preset_name, config in presets.items():
        print(f"  • {preset_name}: {descriptions.get(preset_name, 'No description')}")
        print(f"    - Conditioner: {config.conditioner_sparsity*100:.1f}%")
        print(f"    - Diffusion: {config.diffusion_model_sparsity*100:.1f}%")
        print(f"    - VAE: {config.vae_sparsity*100:.1f}%")


if __name__ == "__main__":
    print("🚀 Starting SDXL Pruner Tests")
    print("=" * 50)
    
    # Test configuration
    test_config_validation()
    test_preset_listing()
    
    # Test pruner functionality
    success = test_sdxl_pruner()
    
    if success:
        print("\n🎉 All tests completed successfully!")
        print("✅ SDXL pruner is ready for use!")
    else:
        print("\n❌ Some tests failed!")
        print("🔧 Please check the implementation.")
        sys.exit(1)
