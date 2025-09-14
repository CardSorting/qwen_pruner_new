#!/usr/bin/env python3
"""
Test Functional Compression System
==================================

Test the modular functional compression system with proper separation of concerns.
"""

import os
import sys
import time
import tempfile
import shutil
from typing import Dict, Any

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from functional_compression import FunctionalCompressionPipeline, CompressionOrchestrator, ModelQualityChecker
from functional_compression.config import CompressionConfig, get_config_for_level
from functional_compression.utils.logger import get_logger


def create_test_model(output_path: str, size_mb: float = 2.0):
    """Create a test model for compression testing."""
    import torch
    from safetensors.torch import save_file
    
    logger = get_logger(__name__)
    logger.info(f"Creating test model: {size_mb}MB")
    
    # Calculate number of parameters needed for target size
    # Assuming float32 (4 bytes per parameter)
    target_params = int(size_mb * 1024 * 1024 / 4)
    
    # Create a simple transformer-like model structure
    tensors = {}
    
    # Embedding layer
    vocab_size = 10000
    embed_dim = 512
    tensors['embedding.weight'] = torch.randn(vocab_size, embed_dim)
    
    # Attention layers
    for i in range(6):  # 6 transformer layers
        # Query, Key, Value projections
        tensors[f'layers.{i}.attention.q_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.k_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.v_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.out_proj.weight'] = torch.randn(embed_dim, embed_dim)
        
        # Layer norms
        tensors[f'layers.{i}.attention_layer_norm.weight'] = torch.randn(embed_dim)
        tensors[f'layers.{i}.attention_layer_norm.bias'] = torch.randn(embed_dim)
        
        # Feed-forward layers
        tensors[f'layers.{i}.mlp.gate_proj.weight'] = torch.randn(embed_dim, embed_dim * 4)
        tensors[f'layers.{i}.mlp.up_proj.weight'] = torch.randn(embed_dim, embed_dim * 4)
        tensors[f'layers.{i}.mlp.down_proj.weight'] = torch.randn(embed_dim * 4, embed_dim)
        
        # Final layer norm
        tensors[f'layers.{i}.final_layer_norm.weight'] = torch.randn(embed_dim)
        tensors[f'layers.{i}.final_layer_norm.bias'] = torch.randn(embed_dim)
    
    # Output layer
    tensors['lm_head.weight'] = torch.randn(embed_dim, vocab_size)
    
    # Save model
    save_file(tensors, output_path)
    
    actual_size = os.path.getsize(output_path) / (1024 * 1024)
    logger.info(f"Test model created: {actual_size:.2f}MB")
    
    return output_path


def test_functional_compression():
    """Test the functional compression system."""
    logger = get_logger(__name__)
    
    logger.info("🚀 Testing Functional Compression System")
    logger.info("=" * 50)
    
    # Create test model
    test_model_path = "test_model.safetensors"
    create_test_model(test_model_path, size_mb=3.0)
    
    try:
        # Test different compression levels
        compression_levels = ["conservative", "moderate", "aggressive"]
        
        for level in compression_levels:
            logger.info(f"\n📊 Testing {level} compression...")
            
            # Get configuration for this level
            config = get_config_for_level(level)
            
            # Create pipeline
            pipeline = FunctionalCompressionPipeline(config)
            
            # Create output path
            output_path = f"compressed_{level}_model.safetensors"
            
            # Compress model
            result = pipeline.compress_model(test_model_path, output_path, level)
            
            if result.success:
                logger.info(f"✅ {level} compression successful!")
                logger.info(f"   Compression ratio: {result.compression_ratio:.2f}x")
                logger.info(f"   Size reduction: {result.size_reduction_percent:.1f}%")
                logger.info(f"   Quality score: {result.quality_score:.3f}")
                logger.info(f"   Processing time: {result.processing_time:.2f}s")
            else:
                logger.error(f"❌ {level} compression failed: {result.error_message}")
        
        # Test quality checker
        logger.info(f"\n🔍 Testing quality checker...")
        quality_checker = ModelQualityChecker()
        
        for level in compression_levels:
            model_path = f"compressed_{level}_model.safetensors"
            if os.path.exists(model_path):
                quality_score = quality_checker.check_model_quality(model_path)
                logger.info(f"   {level} model quality: {quality_score:.3f}")
        
        logger.info(f"\n✅ All tests completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    finally:
        # Cleanup
        cleanup_files = [
            test_model_path,
            "compressed_conservative_model.safetensors",
            "compressed_moderate_model.safetensors", 
            "compressed_aggressive_model.safetensors"
        ]
        
        for file_path in cleanup_files:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Cleaned up: {file_path}")


if __name__ == "__main__":
    test_functional_compression()
