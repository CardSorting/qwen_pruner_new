#!/usr/bin/env python3
"""
Main entry point for the Qwen-Image pruning system.
Run this from the qwen_pruning directory.
"""

import argparse
import os
import sys
from typing import Optional

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sdxl_pruner import SDXLPruner
from sdxl_config import create_sdxl_presets, get_sdxl_preset_descriptions, SDXLPruningConfig, SDXLPruningStrategy
from memory_utils import MemoryUtils
from worker_system_startup import initialize_worker_system, shutdown_worker_system


def main():
    """Main entry point for the pruning system."""
    parser = argparse.ArgumentParser(
        description="Qwen-Image Model Pruning System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic pruning with preset
  python main.py --model_path ../qwen-image-model --preset aggressive

  # Custom pruning configuration
  python main.py --model_path ../qwen-image-model --text_encoder_sparsity 0.3 --transformer_sparsity 0.4

  # Target memory optimization
  python main.py --model_path ../qwen-image-model --target_memory 4.0

  # Analyze model only
  python main.py --model_path ../qwen-image-model --analyze_only

  # List available presets
  python main.py --list_presets
        """
    )
    
    # Model and output options
    parser.add_argument("--model_path", default="../qwen-image-model", 
                       help="Path to Qwen-Image model")
    parser.add_argument("--output_path", default="../qwen-image-model-pruned", 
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
    parser.add_argument("--preserve_architecture", action="store_true", default=True,
                       help="Preserve model architecture during pruning (default: True)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    # Data type options
    parser.add_argument("--model_dtype", choices=["float32", "float16", "bfloat16"], default="float32",
                       help="Model data type (default: float32)")
    parser.add_argument("--use_mixed_precision", action="store_true",
                       help="Enable mixed precision training/inference")
    
    # Additional optimization options
    parser.add_argument("--enable_quantization", action="store_true",
                       help="Enable quantization optimization")
    parser.add_argument("--enable_compilation", action="store_true",
                       help="Enable model compilation optimization")
    parser.add_argument("--enable_memory_optimization", action="store_true", default=True,
                       help="Enable memory optimization (default: True)")
    parser.add_argument("--enable_inference_optimization", action="store_true", default=True,
                       help="Enable inference optimization (default: True)")
    parser.add_argument("--quantization_type", choices=["dynamic", "static", "mixed_precision", "bfloat16"], 
                       default="dynamic", help="Type of quantization to apply")
    parser.add_argument("--compilation_method", choices=["trace", "script"], 
                       default="trace", help="Method for model compilation")
    parser.add_argument("--enable_gradient_checkpointing", action="store_true",
                       help="Enable gradient checkpointing for memory efficiency")
    parser.add_argument("--enable_attention_optimization", action="store_true", default=True,
                       help="Enable attention mechanism optimization (default: True)")
    parser.add_argument("--enable_fast_math", action="store_true", default=True,
                       help="Enable fast math operations (default: True)")
    parser.add_argument("--enable_module_fusion", action="store_true",
                       help="Enable module fusion optimization")
    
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
    
    # Initialize worker system
    print("🚀 Initializing worker system...")
    if not initialize_worker_system():
        print("⚠️ Failed to initialize worker system, continuing with legacy processing")
    
    try:
        # Initialize unified pruner
        pruner = SDXLPruner(args.model_path)
        
        if args.analyze_only:
            # Only analyze the model
            print("Analyzing model structure...")
            analysis = pruner.analyze_model()
            pruner.print_analysis_results(analysis)
            return 0
        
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
        return 1
    
    finally:
        # Shutdown worker system
        print("🛑 Shutting down worker system...")
        shutdown_worker_system()
        print("✅ Worker system shutdown complete")




if __name__ == "__main__":
    sys.exit(main())
