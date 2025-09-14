#!/usr/bin/env python3
"""
SDXL 3GB VRAM Demo Script
========================

Demonstration of how to use the enhanced SDXL pruner to run SDXL on 3GB VRAM systems.
"""

import os
import sys
import argparse
import time
from pathlib import Path

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sdxl_pruner import SDXLPruner
from sdxl_config import create_sdxl_presets, get_sdxl_preset_descriptions
from sdxl_6gb_inference import SDXL6GBInferencePipeline
from logger import setup_logger, get_logger


def demo_pruning_presets(model_path: str):
    """Demonstrate the different 6GB VRAM pruning presets."""
    print("\n" + "="*60)
    print("SDXL 6GB VRAM PRUNING PRESETS DEMO")
    print("="*60)
    
    # Show available presets
    presets = create_sdxl_presets()
    descriptions = get_sdxl_preset_descriptions()
    
    print("\nAvailable 6GB VRAM presets:")
    print("-" * 40)
    
    # Focus on 6GB VRAM presets
    target_presets = ['sdxl_6gb_vram', 'sdxl_6gb_aggressive', 'sdxl_memory']
    
    for preset_name in target_presets:
        if preset_name in presets:
            config = presets[preset_name]
            description = descriptions.get(preset_name, "No description")
            
            print(f"\n📋 {preset_name.upper()}")
            print(f"   {description}")
            print(f"   • Conditioner Sparsity: {config.conditioner_sparsity*100:.1f}%")
            print(f"   • Diffusion Model Sparsity: {config.diffusion_model_sparsity*100:.1f}%")
            print(f"   • VAE Sparsity: {config.vae_sparsity*100:.1f}%")
            print(f"   • Target Memory: {config.target_memory_gb:.1f} GB")
            print(f"   • Max Quality Loss: {config.max_quality_loss*100:.1f}%")
    
    # Demonstrate pruning with sdxl_6gb_vram preset
    print(f"\n🔧 Demonstrating pruning with 'sdxl_6gb_vram' preset...")
    
    try:
        pruner = SDXLPruner(model_path)
        config = presets['sdxl_6gb_vram']
        
        output_path = "./demo_sdxl_6gb_pruned"
        print(f"   Output path: {output_path}")
        
        start_time = time.time()
        result = pruner.prune_model(config, output_path, use_dummy_model=True)
        pruning_time = time.time() - start_time
        
        if result.success:
            print(f"   ✅ Pruning successful!")
            print(f"   ⏱️  Time: {pruning_time:.2f} seconds")
            print(f"   📊 Compression Ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
            print(f"   🎯 Sparsity Achieved: {result.metrics.get('sparsity_achieved', 0.0)*100:.1f}%")
            print(f"   🔧 Optimizations: {', '.join(result.metrics.get('optimizations_applied', []))}")
        else:
            print(f"   ❌ Pruning failed: {result.error_message}")
    
    except Exception as e:
        print(f"   ❌ Demo failed: {e}")


def demo_inference_pipeline(model_path: str):
    """Demonstrate the 6GB VRAM inference pipeline."""
    print("\n" + "="*60)
    print("SDXL 6GB VRAM INFERENCE PIPELINE DEMO")
    print("="*60)
    
    try:
        # Initialize pipeline
        print("\n🚀 Initializing 6GB VRAM inference pipeline...")
        pipeline = SDXL6GBInferencePipeline(model_path)
        
        # Load pipeline
        print("   📥 Loading pipeline with 6GB VRAM optimizations...")
        load_success = pipeline.load_pipeline()
        
        if not load_success:
            print("   ❌ Failed to load pipeline")
            return
        
        print("   ✅ Pipeline loaded successfully!")
        
        # Get memory stats
        stats = pipeline.get_memory_stats()
        print(f"   💾 Current GPU Memory: {stats['current_gpu_memory_gb']:.2f}GB")
        print(f"   🎛️  Optimizations Enabled:")
        for opt_name, enabled in stats['optimizations_enabled'].items():
            status = "✅" if enabled else "❌"
            print(f"      {status} {opt_name.replace('_', ' ').title()}")
        
        # Test image generation
        print(f"\n🎨 Testing image generation...")
        
        test_prompts = [
            "a beautiful landscape with mountains and trees",
            "a futuristic city with flying cars",
            "abstract art with vibrant colors"
        ]
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n   Test {i}: '{prompt}'")
            
            # Standard generation
            print("      🔄 Standard 6GB generation...")
            start_time = time.time()
            image = pipeline.generate_image(
                prompt=prompt,
                width=1024,  # Use native 1024x1024 for 6GB VRAM
                height=1024,
                num_inference_steps=25
            )
            generation_time = time.time() - start_time
            
            if image is not None:
                print(f"      ✅ Generated in {generation_time:.2f}s")
                
                # Save image
                output_path = f"demo_6gb_output_{i}.png"
                image.save(output_path)
                print(f"      💾 Saved to: {output_path}")
            else:
                print(f"      ❌ Generation failed")
            
            # Ultra-low memory generation
            print("      🔄 Ultra-low memory generation...")
            start_time = time.time()
            image = pipeline.generate_image_ultra_low_memory(
                prompt=prompt,
                width=512,
                height=512,
                num_inference_steps=15
            )
            generation_time = time.time() - start_time
            
            if image is not None:
                print(f"      ✅ Generated in {generation_time:.2f}s")
                
                # Save image
                output_path = f"demo_6gb_ultra_low_{i}.png"
                image.save(output_path)
                print(f"      💾 Saved to: {output_path}")
            else:
                print(f"      ❌ Ultra-low memory generation failed")
        
        # Run memory benchmark
        print(f"\n📊 Running memory benchmark...")
        benchmark_results = pipeline.benchmark_memory_usage(num_samples=2)
        
        if benchmark_results.get('average_memory', 0) > 0:
            print(f"   📈 Average Memory Usage: {benchmark_results['average_memory']:.2f}GB")
            print(f"   📊 Max Memory Usage: {benchmark_results['max_memory']:.2f}GB")
            print(f"   📉 Min Memory Usage: {benchmark_results['min_memory']:.2f}GB")
        
    except Exception as e:
        print(f"   ❌ Inference demo failed: {e}")


def demo_memory_analysis(model_path: str):
    """Demonstrate memory analysis and recommendations."""
    print("\n" + "="*60)
    print("SDXL 6GB VRAM MEMORY ANALYSIS DEMO")
    print("="*60)
    
    try:
        from memory_utils import MemoryUtils
        
        memory_utils = MemoryUtils()
        
        # Get current memory usage
        memory_info = memory_utils.get_memory_usage()
        print(f"\n💾 Current Memory Usage:")
        print(f"   System Memory: {memory_info.get('system_used_gb', 0):.2f}GB / {memory_info.get('system_total_gb', 0):.2f}GB")
        
        if 'gpu_allocated_gb' in memory_info:
            print(f"   GPU Memory: {memory_info['gpu_allocated_gb']:.2f}GB / {memory_info['gpu_total_gb']:.2f}GB")
        
        # Estimate SDXL memory requirements
        print(f"\n📊 SDXL Memory Requirements (Estimated):")
        print(f"   Original Model (FP32): ~26GB")
        print(f"   Original Model (FP16): ~13GB")
        print(f"   Inference with Activations: ~15-20GB")
        
        # Get recommendations for 6GB VRAM
        target_memory = 6.0  # GB
        current_memory = 13.0  # Estimated SDXL FP16 memory
        
        recommendations = memory_utils.get_memory_recommendations(target_memory, current_memory)
        
        print(f"\n🎯 Recommendations for 6GB VRAM:")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. {rec}")
        
        # Show memory reduction ratios
        print(f"\n📈 Required Memory Reduction:")
        reduction_ratio = target_memory / current_memory
        print(f"   Target: {target_memory}GB")
        print(f"   Current: {current_memory}GB")
        print(f"   Reduction Ratio: {reduction_ratio:.3f} ({reduction_ratio*100:.1f}% of original)")
        
        if reduction_ratio > 0.3:
            print(f"   ✅ Feasible with balanced optimization")
        elif reduction_ratio > 0.2:
            print(f"   ⚠️  Challenging but achievable with aggressive optimization")
        else:
            print(f"   ❌ Very challenging, may require extreme optimization")
    
    except Exception as e:
        print(f"   ❌ Memory analysis demo failed: {e}")


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="SDXL 6GB VRAM Demo")
    parser.add_argument("--model_path", help="Path to SDXL model file")
    parser.add_argument("--demo_type", choices=['pruning', 'inference', 'memory', 'all'], 
                       default='all', help="Type of demo to run")
    
    args = parser.parse_args()
    
    if not args.model_path:
        print("Error: model_path is required")
        print("Usage: python demo_3gb_vram.py --model_path /path/to/sdxl/model.safetensors")
        print("\nExample:")
        print("python demo_3gb_vram.py --model_path ./model.safetensors --demo_type all")
        return
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return
    
    # Setup logging
    setup_logger()
    
    print("🎯 SDXL 6GB VRAM OPTIMIZATION DEMO")
    print("="*60)
    print(f"Model: {args.model_path}")
    print(f"Demo Type: {args.demo_type}")
    print("="*60)
    
    if args.demo_type in ['pruning', 'all']:
        demo_pruning_presets(args.model_path)
    
    if args.demo_type in ['inference', 'all']:
        demo_inference_pipeline(args.model_path)
    
    if args.demo_type in ['memory', 'all']:
        demo_memory_analysis(args.model_path)
    
    print("\n" + "="*60)
    print("🎉 DEMO COMPLETED!")
    print("="*60)
    
    print("\n📚 Next Steps:")
    print("1. Use 'sdxl_6gb_vram' preset for balanced quality/memory")
    print("2. Use 'sdxl_6gb_aggressive' preset for maximum compression")
    print("3. Test with your specific hardware using test_3gb_vram.py")
    print("4. Adjust generation parameters based on your needs")
    
    print("\n📖 For more information, see SDXL_6GB_VRAM_GUIDE.md")


if __name__ == "__main__":
    main()
