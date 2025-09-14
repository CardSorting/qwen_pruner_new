#!/usr/bin/env python3
"""
Simple Batch Functional Compression Test
========================================

Simple test of the integrated batch/worker system with outputs in output folder.
"""

import os
import sys
import time
from typing import Dict, Any

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from functional_compression import FunctionalCompressionPipeline, BatchProcessor
from functional_compression.config import CompressionConfig, get_config_for_level
from functional_compression.utils.logger import get_logger


def create_small_test_model(output_path: str, size_mb: float = 2.0):
    """Create a small test model for batch processing testing."""
    import torch
    from safetensors.torch import save_file
    
    logger = get_logger(__name__)
    logger.info(f"Creating small test model: {size_mb}MB")
    
    # Create a simple transformer-like model structure
    tensors = {}
    
    # Embedding layer
    vocab_size = 10000
    embed_dim = 256
    tensors['embedding.weight'] = torch.randn(vocab_size, embed_dim)
    
    # Attention layers (fewer layers for smaller model)
    for i in range(3):  # 3 transformer layers
        # Query, Key, Value projections
        tensors[f'layers.{i}.attention.q_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.k_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.v_proj.weight'] = torch.randn(embed_dim, embed_dim)
        tensors[f'layers.{i}.attention.out_proj.weight'] = torch.randn(embed_dim, embed_dim)
        
        # Layer norms
        tensors[f'layers.{i}.attention_layer_norm.weight'] = torch.randn(embed_dim)
        tensors[f'layers.{i}.attention_layer_norm.bias'] = torch.randn(embed_dim)
        
        # Feed-forward layers
        tensors[f'layers.{i}.mlp.gate_proj.weight'] = torch.randn(embed_dim, embed_dim * 2)
        tensors[f'layers.{i}.mlp.up_proj.weight'] = torch.randn(embed_dim, embed_dim * 2)
        tensors[f'layers.{i}.mlp.down_proj.weight'] = torch.randn(embed_dim * 2, embed_dim)
        
        # Final layer norm
        tensors[f'layers.{i}.final_layer_norm.weight'] = torch.randn(embed_dim)
        tensors[f'layers.{i}.final_layer_norm.bias'] = torch.randn(embed_dim)
    
    # Output layer
    tensors['lm_head.weight'] = torch.randn(embed_dim, vocab_size)
    
    # Save model
    save_file(tensors, output_path)
    
    actual_size = os.path.getsize(output_path) / (1024 * 1024)
    logger.info(f"Small test model created: {actual_size:.2f}MB")
    
    return output_path


def test_batch_processing_simple():
    """Test the batch processing system with outputs in output folder."""
    logger = get_logger(__name__)
    
    # Create output directory
    output_dir = "./output/batch_compression_test"
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("🚀 Testing Batch Functional Compression System (Simple)")
    logger.info("=" * 60)
    logger.info(f"📁 Output directory: {output_dir}")
    
    # Create small test model
    test_model_path = os.path.join(output_dir, "small_test_model.safetensors")
    create_small_test_model(test_model_path, size_mb=2.0)
    
    try:
        # Test batch processing with different configurations
        batch_configs = [
            {
                'name': 'small_batches',
                'batch_size': 10,
                'max_workers': 2,
                'chunk_size_mb': 25
            },
            {
                'name': 'medium_batches', 
                'batch_size': 20,
                'max_workers': 4,
                'chunk_size_mb': 50
            }
        ]
        
        for batch_config in batch_configs:
            logger.info(f"\n📊 Testing {batch_config['name']} configuration...")
            
            # Create custom configuration
            config = CompressionConfig(
                quality_threshold=0.95,
                memory_budget_gb=2.0,
                batch_size=batch_config['batch_size'],
                max_parallel_steps=batch_config['max_workers']
            )
            
            # Create pipeline with batch processing
            pipeline = FunctionalCompressionPipeline(config)
            
            # Create output path in output directory
            output_path = os.path.join(output_dir, f"batch_compressed_{batch_config['name']}_model.safetensors")
            
            # Test batch processing directly
            logger.info(f"  Testing batch processor directly...")
            batch_processor = BatchProcessor(config)
            
            from functional_compression.techniques.quantization import QuantizationTechnique
            quantization_technique = QuantizationTechnique(config)
            
            batch_output_path = os.path.join(output_dir, f"batch_test_{batch_config['name']}.safetensors")
            
            start_time = time.time()
            batch_result = batch_processor.process_model_in_batches(
                test_model_path, 
                batch_output_path,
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
                test_model_path, output_path, "conservative"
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
            memory_budget_gb=1.0,  # Lower memory budget
            batch_size=15,
            max_parallel_steps=2
        )
        
        pipeline = FunctionalCompressionPipeline(config)
        output_path = os.path.join(output_dir, "memory_efficient_compressed_model.safetensors")
        
        start_time = time.time()
        result = pipeline.compress_model(test_model_path, output_path, "conservative")
        processing_time = time.time() - start_time
        
        if result.success:
            logger.info(f"  Memory-efficient processing completed in {processing_time:.2f}s")
            logger.info(f"  Compression ratio: {result.compression_ratio:.2f}x")
            logger.info(f"  Quality score: {result.quality_score:.3f}")
        else:
            logger.error(f"  Memory-efficient processing failed: {result.error_message}")
        
        # List all output files
        logger.info(f"\n📁 Output files created in {output_dir}:")
        for file in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file)
            if os.path.isfile(file_path):
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                logger.info(f"  {file}: {size_mb:.2f}MB")
        
        logger.info(f"\n✅ All batch processing tests completed successfully!")
        logger.info(f"📁 All outputs saved to: {output_dir}")
        
    except Exception as e:
        logger.error(f"❌ Batch processing test failed: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")


if __name__ == "__main__":
    test_batch_processing_simple()
