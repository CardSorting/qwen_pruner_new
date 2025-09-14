#!/usr/bin/env python3
"""
Run Batch Compression
====================

Use the BatchProcessor directly to compress the model efficiently
without the complex pipeline that creates temp directory spam.
"""

import os
import sys
import time
from typing import Dict, Any

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from functional_compression import BatchProcessor
from functional_compression.config import CompressionConfig
from functional_compression.techniques.quantization import QuantizationTechnique
from functional_compression.utils.logger import get_logger


def run_batch_compression():
    """Run batch compression using the BatchProcessor directly."""
    logger = get_logger(__name__)
    
    # Input and output paths
    input_model_path = "/Users/bozoegg/Desktop/qwen_pruner_new/model/model.safetensors"
    output_dir = "./output/batch_compression"
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("🚀 Running Batch Compression")
    logger.info("=" * 50)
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
        # Create configuration
        config = CompressionConfig(
            quality_threshold=0.95,
            max_quality_degradation=0.05,
            memory_budget_gb=4.0,
            batch_size=50,
            max_parallel_steps=2
        )
        
        # Create batch processor
        batch_processor = BatchProcessor(config)
        
        # Create compression technique (quantization)
        quantization_technique = QuantizationTechnique(config)
        technique_config = {
            "type": "float16",
            "preserve_critical": True,
            "critical_threshold": 0.1
        }
        
        # Create output path
        output_path = os.path.join(output_dir, "model_compressed.safetensors")
        
        logger.info(f"\n📊 Starting batch compression...")
        logger.info(f"   Technique: {quantization_technique.__class__.__name__}")
        logger.info(f"   Config: {technique_config}")
        
        # Run batch compression
        start_time = time.time()
        result = batch_processor.process_model_in_batches(
            input_model_path, 
            output_path, 
            quantization_technique, 
            technique_config
        )
        processing_time = time.time() - start_time
        
        logger.info(f"   ✅ Batch compression completed!")
        logger.info(f"   📊 Compression ratio: {result['compression_ratio']:.2f}x")
        logger.info(f"   📉 Size reduction: {result['size_reduction_percent']:.1f}%")
        logger.info(f"   ⏱️  Processing time: {processing_time:.2f}s")
        logger.info(f"   💾 Output: {output_path}")
        
        # Verify the output file exists and has reasonable size
        if os.path.exists(output_path):
            output_size_mb = os.path.getsize(output_path) / (1024 * 1024)
            logger.info(f"   📏 Output file size: {output_size_mb:.2f} MB")
            logger.info(f"   ✅ Output file verified!")
            
            # Calculate actual compression
            actual_ratio = model_size_mb / output_size_mb
            actual_reduction = (1 - output_size_mb / model_size_mb) * 100
            logger.info(f"   📊 Actual compression ratio: {actual_ratio:.2f}x")
            logger.info(f"   📉 Actual size reduction: {actual_reduction:.1f}%")
        else:
            logger.error(f"   ❌ Output file not found: {output_path}")
        
        logger.info(f"\n🎉 Batch compression completed successfully!")
        logger.info(f"📁 Results saved in: {output_dir}")
        
    except Exception as e:
        logger.error(f"❌ Batch compression failed: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise


if __name__ == "__main__":
    run_batch_compression()