#!/usr/bin/env python3
"""
SDXL Pruner Usage Example
=========================

Simple example showing how to use the new SDXL-only pruner.
"""

from sdxl_pruner import SDXLPruner
from sdxl_config import create_sdxl_presets, create_custom_sdxl_config
from logger import setup_logger, get_logger


def main():
    """Example usage of the SDXL pruner."""
    # Setup logging
    setup_logger()
    logger = get_logger()
    
    # Example 1: Using a preset
    print("🎯 Example 1: Using SDXL Balanced Preset")
    print("=" * 50)
    
    model_path = "/path/to/your/sdxl/model"  # Replace with actual path
    pruner = SDXLPruner(model_path, force_cpu=True)  # Use force_cpu=True for testing
    
    # Get the balanced preset
    presets = create_sdxl_presets()
    config = presets['sdxl_balanced']
    
    print(f"Using preset: sdxl_balanced")
    print(f"  • Conditioner Sparsity: {config.conditioner_sparsity*100:.1f}%")
    print(f"  • Diffusion Model Sparsity: {config.diffusion_model_sparsity*100:.1f}%")
    print(f"  • VAE Sparsity: {config.vae_sparsity*100:.1f}%")
    print(f"  • Target Memory: {config.target_memory_gb:.1f} GB")
    
    # Prune the model
    result = pruner.prune_model(
        config=config,
        output_path="./pruned_sdxl_model",
        use_dummy_model=True,  # Set to False for real models
        use_unique_names=True
    )
    
    if result.success:
        print("✅ Pruning successful!")
        print(f"  • Compression Ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
        print(f"  • Sparsity Achieved: {result.metrics.get('sparsity_achieved', 0.0)*100:.1f}%")
        print(f"  • Pipeline Completed: {result.metrics.get('pipeline_completed', False)}")
    else:
        print(f"❌ Pruning failed: {result.error_message}")
    
    print("\n" + "=" * 50)
    
    # Example 2: Using custom configuration
    print("🎯 Example 2: Using Custom Configuration")
    print("=" * 50)
    
    # Create custom config
    custom_config = create_custom_sdxl_config(
        conditioner_sparsity=0.10,      # 10% conditioner pruning
        diffusion_model_sparsity=0.15,  # 15% diffusion model pruning
        vae_sparsity=0.05,              # 5% VAE pruning
        target_memory_gb=6.0,           # Target 6GB memory
        max_quality_loss=0.06,          # Max 6% quality loss
        enable_quantization=True,       # Enable quantization
        enable_compilation=False        # Disable compilation
    )
    
    print("Custom configuration:")
    print(f"  • Conditioner Sparsity: {custom_config.conditioner_sparsity*100:.1f}%")
    print(f"  • Diffusion Model Sparsity: {custom_config.diffusion_model_sparsity*100:.1f}%")
    print(f"  • VAE Sparsity: {custom_config.vae_sparsity*100:.1f}%")
    print(f"  • Target Memory: {custom_config.target_memory_gb:.1f} GB")
    print(f"  • Max Quality Loss: {custom_config.max_quality_loss*100:.1f}%")
    print(f"  • Quantization: {custom_config.enable_quantization}")
    print(f"  • Compilation: {custom_config.enable_compilation}")
    
    # Prune with custom config
    result = pruner.prune_model(
        config=custom_config,
        output_path="./custom_pruned_sdxl_model",
        use_dummy_model=True,
        use_unique_names=True
    )
    
    if result.success:
        print("✅ Custom pruning successful!")
        print(f"  • Compression Ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
        print(f"  • Sparsity Achieved: {result.metrics.get('sparsity_achieved', 0.0)*100:.1f}%")
    else:
        print(f"❌ Custom pruning failed: {result.error_message}")
    
    print("\n" + "=" * 50)
    
    # Example 3: Model analysis
    print("🎯 Example 3: Model Analysis")
    print("=" * 50)
    
    try:
        analysis = pruner.analyze_model(model_path)
        print("✅ Model analysis successful!")
        print(f"  • Total Parameters: {analysis.total_parameters:,}")
        print(f"  • Memory Usage: {analysis.memory_usage.get('estimated_gb', 0):.2f} GB")
        print("  • Recommended Sparsity:")
        for component, sparsity in analysis.recommended_sparsity.items():
            print(f"    - {component}: {sparsity*100:.1f}%")
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 Examples completed!")
    print("\n💡 Available SDXL Presets:")
    for preset_name, preset_config in presets.items():
        print(f"  • {preset_name}: {preset_config.conditioner_sparsity*100:.0f}%/{preset_config.diffusion_model_sparsity*100:.0f}%/{preset_config.vae_sparsity*100:.0f}% (conditioner/diffusion/vae)")


if __name__ == "__main__":
    main()
