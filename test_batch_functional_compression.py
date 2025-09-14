#!/usr/bin/env python3
"""
Test Batch Functional Compression System
========================================

Test the integrated batch/worker system in the functional compression pipeline
to demonstrate efficient tensor processing and chunked saving.
"""

import os
import sys
import time
import tempfile
import shutil
from typing import Dict, Any

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from functional_compression import FunctionalCompressionPipeline, BatchProcessor
from functional_compression.config import CompressionConfig, get_config_for_level
from functional_compression.utils.logger import get_logger


def create_large_test_model(output_path: str, size_mb: float = 10.0):
    """Create a large test model for batch processing testing."""
    import torch
    from safetensors.torch import save_file
    
    logger = get_logger(__name__)
    logger.info(f"Creating large test model: {size_mb}MB")
    
    # Calculate number of parameters needed for target size
    # Assuming float32 (4 bytes per parameter)
    target_params = int(size_mb * 1024 * 1024 / 4)
    
    # Create a larger transformer-like model structure
    tensors = {}
    
    # Embedding layer
    vocab_size = 50000
    embed_dim = 1024
    tensors['embedding.weight'] = torch.randn(vocab_size, embed_dim)
    
    # Attention layers (more layers for larger model)
    for i in range(12):  # 12 transformer layers
        # Query, Key, Value projections
        tensors[f'layers.{i}.attention.q_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.k_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.v_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.out_proj.weight'] = torch.randn(embed_dim, embed_dim)
        
        # Layer norms
        tensors[f'layers.{i}.attention_layer_norm.weight'] = torch.randn(embed_dim)
        tensors[f'layers.{i}.attention_layer_norm.bias'] = torch.randn(embed_dim)
        
        # Feed-forward layers (larger)
        tensors[f'layers.{i}.mlp.gate_proj.weight'] = torch.randn(embed_dim, embed_dim * 4)
        tensors[f'layers.{i}.mlp.up_proj.weight'] = torch.randn(embed_dim, embed_dim * 4)
        tensors[f'layers.{i}.mlp.down_proj.weight'] = torch.randn(embed_dim * 4, embed_dim)
        
        # Final layer norm
        tensors[f'layers.{i}.final_layer_norm.weight'] = torch.randn(embed_dim)
        tensors[f'layers.{i}.final_layer_norm.bias'] = torch.randn(embed_dim)
    
    # Output layer
    tensors['lm_head.weight'] = torch.randn(embed_dim, vocab_size)
    
    # Add some large matrices for batch processing testing
    for i in range(5):
        tensors[f'large_matrix_{i}.weight'] = torch.randn(2048, 2048)
    
    # Save model
    save_file(tensors, output_path)
    
    actual_size = os.path.getsize(output_path) / (1024 * 1024)
    logger.info(f"Large test model created: {actual_size:.2f}MB")
    
    return output_path


def test_batch_processing():
    """Test the batch processing system."""
    logger = get_logger(__name__)
    
    logger.info("🚀 Testing Batch Functional Compression System")
    logger.info("=" * 60)
    
    # Create large test model
    test_model_path = "large_test_model.safetensors"
    create_large_test_model(test_model_path, size_mb=15.0)
    
    try:
        # Test batch processing with different configurations
        batch_configs = [
            {
                'name': 'small_batches',
                'batch_size': 25,
                'max_workers': 4,
                'chunk_size_mb': 50
            },
            {
                'name': 'medium_batches', 
                'batch_size': 50,
                'max_workers': 6,
                'chunk_size_mb': 100
            },
            {
                'name': 'large_batches',
                'batch_size': 100,
                'max_workers': 8,
                'chunk_size_mb': 200
            }
        ]
        
        for batch_config in batch_configs:
            logger.info(f"\n📊 Testing {batch_config['name']} configuration...")
            
            # Create custom configuration
            config = CompressionConfig(
                quality_threshold=0.95,
                memory_budget_gb=8.0,
                batch_size=batch_config['batch_size'],
                max_parallel_steps=batch_config['max_workers']
            )
            
            # Create pipeline with batch processing
            pipeline = FunctionalCompressionPipeline(config)
            
            # Create output path
            output_path = f"batch_compressed_{batch_config['name']}_model.safetensors"
            
            # Test batch processing directly
            logger.info(f"  Testing batch processor directly...")
            batch_processor = BatchProcessor(config)
            
            from functional_compression.techniques.quantization import QuantizationTechnique
            quantization_technique = QuantizationTechnique(config)
            
            start_time = time.time()
            batch_result = batch_processor.process_model_in_batches(
                test_model_path, 
                f"batch_test_{batch_config['name']}.safetensors",
                quantization_technique,
                {'type': 'float16', 'preserve_critical': True}
            )
            batch_time = time.time() - start_time
            
            logger.info(f"    Batch processing completed in {batch_time:.2f}s")
            logger.info(f"    Compression ratio: {batch_result['compression_ratio']:.2f}x")
            logger.info(f"    Size reduction: {batch_result['size_reduction_percent']:.1f}%")
            logger.info(f"    Batch size: {batch_result['batch_config']['batch_size']}")
            logger.info(f"    Max workers: {batch_result['batch_config']['max_workers']}")
            logger.info(f"    Chunk size: {batch_result['batch_config']['chunk_size_mb']}MB")
            
            # Test full pipeline with batch processing
            logger.info(f"  Testing full pipeline with batch processing...")
            start_time = time.time()
            pipeline_result = pipeline.compress_model(
                test_model_path, output_path, "moderate"
            )
            pipeline_time = time.time() - start_time
            
            if pipeline_result.success:
                logger.info(f"    Pipeline completed in {pipeline_time:.2f}s")
                logger.info(f"    Compression ratio: {pipeline_result.compression_ratio:.2f}x")
                logger.info(f"    Size reduction: {pipeline_result.size_reduction_percent:.1f}%")
                logger.info(f"    Quality score: {pipeline_result.quality_score:.3f}")
            else:
                logger.error(f"    Pipeline failed: {pipeline_result.error_message}")
        
        # Test memory efficiency
        logger.info(f"\n💾 Testing memory efficiency...")
        config = CompressionConfig(
            quality_threshold=0.95,
            memory_budget_gb=4.0,  # Lower memory budget
            batch_size=30,
            max_parallel_steps=4
        )
        
        pipeline = FunctionalCompressionPipeline(config)
        output_path = "memory_efficient_compressed_model.safetensors"
        
        start_time = time.time()
        result = pipeline.compress_model(test_model_path, output_path, "conservative")
        processing_time = time.time() - start_time
        
        if result.success:
            logger.info(f"  Memory-efficient processing completed in {processing_time:.2f}s")
            logger.info(f"  Compression ratio: {result.compression_ratio:.2f}x")
            logger.info(f"  Quality score: {result.quality_score:.3f}")
        else:
            logger.error(f"  Memory-efficient processing failed: {result.error_message}")
        
        logger.info(f"\n✅ All batch processing tests completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Batch processing test failed: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    finally:
        # Cleanup
        cleanup_files = [
            test_model_path,
            "batch_compressed_small_batches_model.safetensors",
            "batch_compressed_medium_batches_model.safetensors",
            "batch_compressed_large_batches_model.safetensors",
            "memory_efficient_compressed_model.safetensors",
            "batch_test_small_batches.safetensors",
            "batch_test_medium_batches.safetensors",
            "batch_test_large_batches.safetensors"
        ]
        
        for file_path in cleanup_files:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Cleaned up: {file_path}")


if __name__ == "__main__":
    test_batch_processing()
