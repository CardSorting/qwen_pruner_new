#!/usr/bin/env python3
"""
Main entry point for the Qwen-Image pruning system.
This script should be run from the qwen_pruning directory.
"""

import argparse
import os
import sys
from typing import Optional

# Add the parent directory to Python path to access the qwen_pruning package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from the SDXL pruner
from sdxl_pruner import SDXLPruner
from sdxl_config import create_sdxl_presets, get_sdxl_preset_descriptions, SDXLPruningConfig, SDXLPruningStrategy
from memory_utils import MemoryUtils


def main():
    """Main entry point for the pruning system."""
    parser = argparse.ArgumentParser(
        description="Qwen-Image Model Pruning System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic pruning with preset
  python run_pruning.py --model_path ../Qwen-Image --preset aggressive

  # Custom pruning configuration
  python run_pruning.py --model_path ../Qwen-Image --text_encoder_sparsity 0.3 --transformer_sparsity 0.4

  # Target memory optimization
  python run_pruning.py --model_path ../Qwen-Image --target_memory 4.0

  # Analyze model only
  python run_pruning.py --model_path ../Qwen-Image --analyze_only

  # List available presets
  python run_pruning.py --list_presets
        """
    )
    
    # Model and output options
    parser.add_argument("--model_path", default="../Qwen-Image", 
                       help="Path to Qwen-Image model")
    parser.add_argument("--output_path", default="../Qwen-Image-pruned", 
                       help="Output path for pruned model")
    
    # Pruning strategy options
    parser.add_argument("--preset", choices=list(create_sdxl_presets().keys()),
                       help="Use a predefined pruning preset")
    parser.add_argument("--strategy", choices=["structured", "unstructured", "hybrid", "progressive"],
                       default="hybrid", help="Pruning strategy")
    parser.add_argument("--method", choices=["magnitude", "gradient", "activation", "taylor", "snip", "grasp"],
                       default="magnitude", help="Pruning method")
    
    # Structured pruning options
    parser.add_argument("--text_encoder_layers", type=int, nargs="+",
                       help="Text encoder layers to remove (indices)")
    parser.add_argument("--transformer_layers", type=int, nargs="+",
                       help="Transformer layers to remove (indices)")
    parser.add_argument("--attention_heads", type=str,
                       help="Attention heads to remove (format: 'layer_idx:head1,head2;layer_idx:head3,head4')")
    
    # Unstructured pruning options
    parser.add_argument("--text_encoder_sparsity", type=float, default=0.0,
                       help="Text encoder sparsity (0.0-1.0)")
    parser.add_argument("--transformer_sparsity", type=float, default=0.0,
                       help="Transformer sparsity (0.0-1.0)")
    parser.add_argument("--vae_sparsity", type=float, default=0.0,
                       help="VAE sparsity (0.0-1.0)")
    
    # Progressive pruning options
    parser.add_argument("--progressive_steps", type=int, default=5,
                       help="Number of progressive pruning steps")
    parser.add_argument("--evaluation_interval", type=int, default=1,
                       help="Evaluation interval for progressive pruning")
    
    # Memory and quality options
    parser.add_argument("--target_memory", type=float,
                       help="Target memory usage in GB")
    parser.add_argument("--max_quality_loss", type=float, default=0.15,
                       help="Maximum acceptable quality loss (0.0-1.0)")
    
    # Analysis and utility options
    parser.add_argument("--analyze_only", action="store_true",
                       help="Only analyze the model, don't prune")
    parser.add_argument("--list_presets", action="store_true",
                       help="List available pruning presets")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    parser.add_argument("--preserve_architecture", action="store_true", default=True,
                       help="Preserve model architecture during pruning")
    
    # Data type options
    parser.add_argument("--model_dtype", type=str, default="float32",
                       help="Model data type (float32, float16, bfloat16)")
    parser.add_argument("--use_mixed_precision", action="store_true",
                       help="Use mixed precision")
    
    # Additional optimization options
    parser.add_argument("--enable_quantization", action="store_true",
                       help="Enable quantization")
    parser.add_argument("--enable_compilation", action="store_true",
                       help="Enable model compilation")
    parser.add_argument("--enable_memory_optimization", action="store_true", default=True,
                       help="Enable memory optimization")
    parser.add_argument("--enable_inference_optimization", action="store_true", default=True,
                       help="Enable inference optimization")
    parser.add_argument("--quantization_type", type=str, default="dynamic",
                       help="Quantization type (dynamic, static, mixed_precision, bfloat16)")
    parser.add_argument("--compilation_method", type=str, default="trace",
                       help="Compilation method (trace, script)")
    parser.add_argument("--enable_gradient_checkpointing", action="store_true",
                       help="Enable gradient checkpointing")
    parser.add_argument("--enable_attention_optimization", action="store_true", default=True,
                       help="Enable attention optimization")
    parser.add_argument("--enable_fast_math", action="store_true", default=True,
                       help="Enable fast math")
    parser.add_argument("--enable_module_fusion", action="store_true",
                       help="Enable module fusion")
    
    # Testing options
    parser.add_argument("--run_diffusers_test", action="store_true",
                       help="Run diffusers test after pruning")
    
    # Memory management options
    parser.add_argument("--force_cpu", action="store_true",
                       help="Force CPU usage")
    parser.add_argument("--use_dummy_model", action="store_true",
                       help="Use dummy model for testing")
    parser.add_argument("--no_unique_names", action="store_true",
                       help="Don't use unique names for output")
    parser.add_argument("--clear_gpu_cache", action="store_true",
                       help="Clear GPU cache before pruning")
    parser.add_argument("--memory_efficient", action="store_true",
                       help="Enable memory-efficient pruning")
    parser.add_argument("--ultra_aggressive_memory", action="store_true",
                       help="Enable ultra-aggressive memory management")
    parser.add_argument("--extreme_memory", action="store_true",
                       help="Enable extreme memory management")
    parser.add_argument("--pinhole_memory", action="store_true",
                       help="Enable pinhole memory management")
    parser.add_argument("--nano_memory", action="store_true",
                       help="Enable nano memory management")
    parser.add_argument("--pico_memory", action="store_true",
                       help="Enable pico memory management")
    parser.add_argument("--advanced_cpu", action="store_true",
                       help="Enable advanced CPU processing")
    parser.add_argument("--high_performance_cpu", action="store_true",
                       help="Enable high-performance CPU processing")
    parser.add_argument("--cpu_chunk_size", type=int, default=1000000,
                       help="CPU chunk size")
    parser.add_argument("--cpu_sample_size", type=int, default=100000,
                       help="CPU sample size")
    parser.add_argument("--cpu_optimization", type=int, default=2,
                       help="CPU optimization level (0-4)")
    
    args = parser.parse_args()
    
    # Handle special commands
    if args.list_presets:
        presets = create_sdxl_presets()
        descriptions = get_sdxl_preset_descriptions()
        print("\n🎯 SDXL-Optimized Pruning Presets:")
        print("=" * 50)
        for preset_name, config in presets.items():
            print(f"\n📋 {preset_name.upper()}")
            print(f"   {descriptions.get(preset_name, 'No description available')}")
            print(f"   • Conditioner Sparsity: {config.conditioner_sparsity*100:.1f}%")
            print(f"   • Diffusion Model Sparsity: {config.diffusion_model_sparsity*100:.1f}%")
            print(f"   • VAE Sparsity: {config.vae_sparsity*100:.1f}%")
            print(f"   • Target Memory: {config.target_memory_gb:.1f} GB")
            print(f"   • Max Quality Loss: {config.max_quality_loss*100:.1f}%")
        print(f"\n💡 Recommended for SDXL: sdxl_balanced (good balance) or sdxl_quality (maximum quality)")
        return
    
    # Validate model path
    if not os.path.exists(args.model_path):
        print(f"Error: Model path '{args.model_path}' does not exist")
        return 1
    
    # Initialize memory utils
    memory_utils = MemoryUtils()
    memory_utils.print_memory_usage("Initial")
    
    try:
        # Initialize unified pruner
        pruner = SDXLPruner(args.model_path)
        
        if args.analyze_only:
            # Only analyze the model
            print("Analyzing model structure...")
            analysis = pruner.analyze_model()
            pruner.print_analysis_results(analysis)
            return 0
        
        # Create pruning configuration
        # Get configuration from preset
        presets = create_sdxl_presets()
        if args.preset not in presets:
            print(f"Error: Unknown preset '{args.preset}'")
            print(f"Available presets: {', '.join(presets.keys())}")
            return 1
        
        config = presets[args.preset]
        
        print(f"Using preset: {args.preset}")
        print(f"  • Conditioner Sparsity: {config.conditioner_sparsity*100:.1f}%")
        print(f"  • Diffusion Model Sparsity: {config.diffusion_model_sparsity*100:.1f}%")
        print(f"  • VAE Sparsity: {config.vae_sparsity*100:.1f}%")
        print(f"  • Target Memory: {config.target_memory_gb:.1f} GB")
        print(f"  • Max Quality Loss: {config.max_quality_loss*100:.1f}%")
        
        # Perform pruning
        print("Starting SDXL model pruning...")
        result = pruner.prune_model(config, args.output_path)
        
        # Print results
        if result.success:
            print("✅ SDXL pruning completed successfully!")
            print(f"   Compression Ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
            print(f"   Sparsity Achieved: {result.metrics.get('sparsity_achieved', 0.0)*100:.1f}%")
            print(f"   Pipeline Completed: {result.metrics.get('pipeline_completed', False)}")
        else:
            print(f"❌ SDXL pruning failed: {result.error_message}")
        
        if result.success:
            print(f"\n✅ Pruning completed successfully!")
            print(f"Pruned model saved to: {args.output_path}")
        else:
            print(f"\n❌ Pruning failed: {result.error_message}")
            return 1
        
        # Print final memory usage
        memory_utils.print_memory_usage("Final")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1




if __name__ == "__main__":
    sys.exit(main())
