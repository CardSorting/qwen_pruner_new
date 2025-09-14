#!/usr/bin/env python3
"""
Compress Real Model with Functional Compression System
=====================================================

Compress the actual model while ensuring architecture retention and functionality.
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


def compress_real_model():
    """Compress the real model using our functional compression system."""
    logger = get_logger(__name__)
    
    # Input and output paths
    input_model_path = "/Users/bozoegg/Desktop/qwen_pruner_new/model/model.safetensors"
    output_dir = "./output/real_model_compression"
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("🚀 Compressing Real Model with Functional Compression System")
    logger.info("=" * 70)
    logger.info(f"📁 Input model: {input_model_path}")
    logger.info(f"📁 Output directory: {output_dir}")
    
    # Check if input model exists
    if not os.path.exists(input_model_path):
        logger.error(f"❌ Input model not found: {input_model_path}")
        return
    
    # Get model size
    model_size_mb = os.path.getsize(input_model_path) / (1024 * 1024)
    logger.info(f"📊 Original model size: {model_size_mb:.2f} MB")
    
    try:
        # Test different compression levels with architecture preservation
        compression_levels = [
            {
                'name': 'conservative',
                'config': get_config_for_level('conservative'),
                'description': 'Minimal compression, maximum quality preservation'
            },
            {
                'name': 'moderate', 
                'config': get_config_for_level('moderate'),
                'description': 'Balanced compression with quality monitoring'
            }
        ]
        
        results = {}
        
        for level_info in compression_levels:
            level_name = level_info['name']
            config = level_info['config']
            description = level_info['description']
            
            logger.info(f"\n📊 Testing {level_name} compression...")
            logger.info(f"   {description}")
            
            # Create output path
            output_path = os.path.join(output_dir, f"compressed_{level_name}_model.safetensors")
            
            # Create pipeline with architecture preservation focus
            pipeline = FunctionalCompressionPipeline(config)
            
            # Compress model
            start_time = time.time()
            result = pipeline.compress_model(input_model_path, output_path, level_name)
            processing_time = time.time() - start_time
            
            if result.success:
                logger.info(f"✅ {level_name} compression successful!")
                logger.info(f"   Compression ratio: {result.compression_ratio:.2f}x")
                logger.info(f"   Size reduction: {result.size_reduction_percent:.1f}%")
                logger.info(f"   Quality score: {result.quality_score:.3f}")
                logger.info(f"   Processing time: {processing_time:.2f}s")
                logger.info(f"   Final size: {result.compressed_size_mb:.2f} MB")
                
                results[level_name] = {
                    'success': True,
                    'compression_ratio': result.compression_ratio,
                    'size_reduction_percent': result.size_reduction_percent,
                    'quality_score': result.quality_score,
                    'processing_time': processing_time,
                    'final_size_mb': result.compressed_size_mb
                }
            else:
                logger.error(f"❌ {level_name} compression failed: {result.error_message}")
                results[level_name] = {
                    'success': False,
                    'error': result.error_message
                }
        
        # Test batch processing directly for comparison
        logger.info(f"\n🔄 Testing direct batch processing...")
        config = CompressionConfig(
            quality_threshold=0.95,
            memory_budget_gb=8.0,  # Increased for large model
            batch_size=50,         # Larger batch size for efficiency
            max_parallel_steps=6   # More parallel steps
        )
        
        batch_processor = BatchProcessor(config)
        from functional_compression.techniques.quantization import QuantizationTechnique
        quantization_technique = QuantizationTechnique(config)
        
        batch_output_path = os.path.join(output_dir, "batch_processed_model.safetensors")
        
        start_time = time.time()
        batch_result = batch_processor.process_model_in_batches(
            input_model_path,
            batch_output_path,
            quantization_technique,
            {'type': 'float16', 'preserve_critical': True, 'critical_threshold': 0.05}
        )
        batch_time = time.time() - start_time
        
        logger.info(f"✅ Batch processing completed in {batch_time:.2f}s")
        logger.info(f"   Compression ratio: {batch_result['compression_ratio']:.2f}x")
        logger.info(f"   Size reduction: {batch_result['size_reduction_percent']:.1f}%")
        logger.info(f"   Batch size: {batch_result['batch_config']['batch_size']}")
        logger.info(f"   Max workers: {batch_result['batch_config']['max_workers']}")
        
        # Summary
        logger.info(f"\n📋 Compression Summary:")
        logger.info(f"   Original model: {model_size_mb:.2f} MB")
        
        for level_name, result in results.items():
            if result['success']:
                logger.info(f"   {level_name}: {result['final_size_mb']:.2f} MB "
                          f"({result['compression_ratio']:.2f}x, {result['quality_score']:.3f} quality)")
            else:
                logger.info(f"   {level_name}: FAILED - {result['error']}")
        
        # List all output files
        logger.info(f"\n📁 Output files created in {output_dir}:")
        for file in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file)
            if os.path.isfile(file_path):
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                logger.info(f"   {file}: {size_mb:.2f}MB")
        
        logger.info(f"\n✅ Real model compression completed successfully!")
        logger.info(f"📁 All outputs saved to: {output_dir}")
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Real model compression failed: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return None


if __name__ == "__main__":
    compress_real_model()
