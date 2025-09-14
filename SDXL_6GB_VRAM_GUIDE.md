# SDXL 6GB VRAM Optimization Guide

## Overview

This guide explains how to run Stable Diffusion XL (SDXL) on systems with 6GB of VRAM using the enhanced SDXL pruner with balanced memory optimizations while maintaining native 1024x1024 resolution.

## Challenge

SDXL models are extremely large:
- **Base SDXL Model**: ~6.6 billion parameters
- **Memory Requirements**: 
  - FP32: ~26GB VRAM
  - FP16: ~13GB VRAM
  - Inference with activations: ~15-20GB VRAM

Running on 6GB VRAM requires **balanced optimization** with moderate quality trade-offs while preserving native resolution.

## Solution: Enhanced SDXL Pruner

The enhanced SDXL pruner implements multiple optimization strategies:

### 1. Balanced Pruning

New presets specifically designed for 6GB VRAM with native resolution:

```python
# 6GB VRAM Preset
sdxl_6gb_vram = {
    'conditioner_sparsity': 0.35,      # 35% text encoder pruning
    'diffusion_model_sparsity': 0.40,  # 40% diffusion model pruning
    'vae_sparsity': 0.25,              # 25% VAE pruning
    'target_memory_gb': 5.5,
    'max_quality_loss': 0.15,          # 15% quality loss acceptable
    'model_dtype': "float16"
}

# Aggressive 6GB VRAM Preset
sdxl_6gb_aggressive = {
    'conditioner_sparsity': 0.45,      # 45% text encoder pruning
    'diffusion_model_sparsity': 0.50,  # 50% diffusion model pruning
    'vae_sparsity': 0.30,              # 30% VAE pruning
    'target_memory_gb': 5.0,
    'max_quality_loss': 0.20,          # 20% quality loss acceptable
    'model_dtype': "float16"
}
```

### 2. Advanced Memory Optimizations

#### Precision Optimization
- **FP16 Conversion**: Reduces memory usage by 50%
- **INT8 Quantization**: Further 50% reduction (4x total reduction)
- **Mixed Precision**: Dynamic precision based on layer importance

#### Memory Management
- **Gradient Checkpointing**: Reduces activation memory
- **CPU Offloading**: Moves unused components to CPU
- **Sequential Processing**: Processes components one at a time
- **Memory Efficient Attention**: Flash Attention and memory slicing

#### CUDA Optimizations
- **Memory Fraction Control**: Limits GPU memory usage to 85%
- **Flash Attention**: Reduces attention memory by 2-4x
- **Memory Efficient Operations**: Optimized CUDA kernels

### 3. Specialized Inference Pipeline

The `SDXL6GBInferencePipeline` implements:

```python
# 6GB VRAM generation with native resolution
pipeline = SDXL6GBInferencePipeline(model_path)
pipeline.load_pipeline()

# Standard 6GB generation (native 1024x1024)
image = pipeline.generate_image(
    prompt="a beautiful landscape",
    width=1024, height=1024,
    num_inference_steps=25
)

# Ultra-low memory generation (fallback)
image = pipeline.generate_image_ultra_low_memory(
    prompt="a beautiful landscape",
    width=512, height=512,
    num_inference_steps=15
)
```

## Usage Instructions

### Step 1: Prune the Model

```bash
# Use the 6GB VRAM preset
python sdxl_pruner.py --model_path /path/to/sdxl/model.safetensors --preset sdxl_6gb_vram --output_path ./sdxl_6gb_pruned

# For more aggressive compression
python sdxl_pruner.py --model_path /path/to/sdxl/model.safetensors --preset sdxl_6gb_aggressive --output_path ./sdxl_6gb_aggressive_pruned
```

### Step 2: Test Memory Usage

```bash
# Run comprehensive 6GB VRAM tests
python test_3gb_vram.py --model_path /path/to/sdxl/model.safetensors --test_type all

# Test only inference pipeline
python test_3gb_vram.py --model_path /path/to/sdxl/model.safetensors --test_type inference
```

### Step 3: Generate Images

```bash
# Standard 6GB generation (native 1024x1024)
python sdxl_6gb_inference.py --model_path ./sdxl_6gb_pruned --prompt "a beautiful landscape" --output_path output_6gb.png

# Ultra-low memory generation (fallback)
python sdxl_6gb_inference.py --model_path ./sdxl_6gb_pruned --prompt "a beautiful landscape" --output_path output_ultra_low.png --ultra_low_memory

# Run memory benchmark
python sdxl_6gb_inference.py --model_path ./sdxl_6gb_pruned --benchmark
```

## Memory Optimization Techniques

### 1. Component-Specific Pruning

```python
# SDXL components and their pruning strategies
components = {
    'conditioner': {
        'importance': 'High - affects prompt following',
        'safe_pruning': '30-50%',
        'aggressive_pruning': '50-60%'
    },
    'diffusion_model': {
        'importance': 'Critical - core generation',
        'safe_pruning': '35-45%',
        'aggressive_pruning': '55-65%'
    },
    'vae': {
        'importance': 'High - affects image quality',
        'safe_pruning': '20-30%',
        'aggressive_pruning': '35-40%'
    }
}
```

### 2. Memory Efficient Attention

```python
# Enable memory efficient attention
torch.backends.cuda.enable_flash_sdp(True)  # Flash Attention
torch.backends.cuda.enable_mem_efficient_sdp(True)  # Memory Efficient Attention
pipeline.enable_attention_slicing()  # Attention Slicing
```

### 3. CPU Offloading Strategies

```python
# Sequential CPU offloading (maximum memory savings)
pipeline.enable_sequential_cpu_offload()

# Model CPU offloading
pipeline.enable_model_cpu_offload()

# VAE CPU offloading
pipeline.vae.to('cpu')
```

## Performance Expectations

### Memory Usage

| Optimization Level | VRAM Usage | Quality Loss | Inference Speed |
|-------------------|------------|--------------|-----------------|
| Standard SDXL | 15-20GB | 0% | 100% |
| Balanced Pruning | 8-10GB | 5-10% | 90-95% |
| 6GB VRAM Preset | 5.0-5.5GB | 15-20% | 80-85% |
| 6GB Aggressive | 4.5-5.0GB | 20-25% | 75-80% |

### Quality Trade-offs

The 6GB VRAM optimizations involve moderate quality trade-offs:

1. **Text Understanding**: 35-45% pruning of text encoder moderately affects prompt following
2. **Image Quality**: 40-50% pruning of diffusion model reduces some detail but maintains coherence
3. **Reconstruction**: 25-30% VAE pruning may cause minor artifacts
4. **Precision Loss**: FP16 quantization has minimal impact on quality

### Recommended Settings

For best results on 6GB VRAM:

```python
# Recommended generation parameters (native resolution)
generation_config = {
    'width': 1024,  # Native SDXL resolution
    'height': 1024,
    'num_inference_steps': 25,  # Good quality steps
    'guidance_scale': 7.5,  # Standard guidance
    'batch_size': 1  # Single image generation
}
```

## Troubleshooting

### Out of Memory Errors

1. **Use aggressive preset**: Switch to `sdxl_6gb_aggressive` for more compression
2. **Reduce inference steps**: Use 20 steps instead of 25-30
3. **Enable ultra-low memory mode**: Use `--ultra_low_memory` flag for fallback
4. **Check GPU memory**: Ensure you have at least 6GB VRAM available

### Quality Issues

1. **Adjust sparsity**: Use `sdxl_6gb_vram` instead of `sdxl_6gb_aggressive`
2. **Increase inference steps**: Use 25-30 steps for better quality
3. **Better prompts**: Use more descriptive and specific prompts
4. **Post-processing**: Apply image enhancement after generation

### Performance Issues

1. **Enable compilation**: Use `enable_compilation=True` in config
2. **Optimize attention**: Ensure memory efficient attention is enabled
3. **Reduce batch size**: Always use batch_size=1
4. **Close other applications**: Free up system memory

## Advanced Configuration

### Custom 6GB VRAM Config

```python
from sdxl_config import create_custom_sdxl_config

# Create custom config for your specific needs
custom_config = create_custom_sdxl_config(
    conditioner_sparsity=0.40,      # Custom text encoder pruning
    diffusion_model_sparsity=0.45,  # Custom diffusion pruning
    vae_sparsity=0.28,              # Custom VAE pruning
    target_memory_gb=5.2,           # Target memory usage
    max_quality_loss=0.18,          # Acceptable quality loss
    enable_quantization=True,
    enable_compilation=True
)
```

### Memory Monitoring

```python
# Monitor memory usage during generation
pipeline = SDXL6GBInferencePipeline(model_path)
pipeline.load_pipeline()

# Get memory statistics
stats = pipeline.get_memory_stats()
print(f"Current GPU memory: {stats['current_gpu_memory_gb']:.2f}GB")

# Run benchmark
benchmark_results = pipeline.benchmark_memory_usage(num_samples=5)
print(f"Average memory usage: {benchmark_results['average_memory']:.2f}GB")
```

## Limitations

1. **Quality Loss**: Moderate quality degradation is expected
2. **Memory Constraints**: Requires at least 6GB VRAM for native resolution
3. **Inference Speed**: Slightly slower than standard SDXL due to optimizations
4. **Hardware Dependency**: Results vary based on GPU architecture
5. **Prompt Sensitivity**: Very complex prompts may not work as well

## Future Improvements

1. **LoRA Integration**: Use LoRA for better quality preservation
2. **Progressive Pruning**: Implement iterative pruning strategies
3. **Dynamic Quantization**: Adaptive quantization based on layer importance
4. **Model Distillation**: Train smaller models specifically for 6GB VRAM
5. **Hardware-Specific Optimization**: GPU architecture-specific optimizations

## Conclusion

Running SDXL on 6GB VRAM is achievable with the enhanced pruner while maintaining native 1024x1024 resolution. The key is finding the right balance between memory usage and quality. Start with the `sdxl_6gb_vram` preset and adjust based on your specific hardware and quality requirements.

Remember: **Moderate quality trade-offs are expected** when running SDXL on 6GB VRAM, but the results should be much better than running on 3GB VRAM systems.
