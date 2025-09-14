"""
SDXL-Specific Configuration Management
=====================================

Streamlined configuration specifically for SDXL model pruning.
Removes unnecessary complexity and focuses on SDXL-specific optimizations.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


class SDXLPruningStrategy(Enum):
    """SDXL-specific pruning strategies."""
    CONSERVATIVE = "conservative"  # Maximum quality preservation
    BALANCED = "balanced"         # Good balance of size and quality
    AGGRESSIVE = "aggressive"     # Maximum size reduction
    CUSTOM = "custom"            # User-defined settings


@dataclass
class SDXLPruningConfig:
    """Streamlined configuration for SDXL model pruning."""
    
    # Strategy selection
    strategy: SDXLPruningStrategy = SDXLPruningStrategy.BALANCED
    
    # SDXL Component-specific sparsity (0.0 = no pruning, 1.0 = remove all)
    conditioner_sparsity: float = 0.15      # Text encoder/conditioner sparsity
    diffusion_model_sparsity: float = 0.18  # Main diffusion model sparsity
    vae_sparsity: float = 0.08              # VAE sparsity (keep low for quality)
    
    # Pruning parameters
    magnitude_threshold: float = 0.01       # Minimum magnitude to keep
    preserve_architecture: bool = True      # Always preserve SDXL architecture
    
    # Quality and memory targets
    target_memory_gb: float = 5.5           # Target memory usage
    max_quality_loss: float = 0.08          # Maximum acceptable quality loss
    
    # Optimization options
    enable_quantization: bool = True        # Enable dynamic quantization
    enable_compilation: bool = False        # Enable model compilation
    enable_memory_optimization: bool = True # Enable memory optimizations
    enable_inference_optimization: bool = True # Enable inference optimizations
    
    # Data type options
    model_dtype: str = "float32"           # Model data type
    use_mixed_precision: bool = False      # Use mixed precision
    
    # Advanced options
    adaptive_pruning: bool = True          # Use adaptive pruning thresholds
    soft_pruning: bool = True              # Use soft pruning for critical components
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Enum):
                result[key] = value.value
            else:
                result[key] = value
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SDXLPruningConfig':
        """Create config from dictionary."""
        # Convert enum values back
        if 'strategy' in data:
            data['strategy'] = SDXLPruningStrategy(data['strategy'])
        return cls(**data)


def create_sdxl_presets() -> Dict[str, SDXLPruningConfig]:
    """Create SDXL-specific pruning presets."""
    presets = {}
    
    # Conservative preset - maximum quality preservation
    presets['sdxl_conservative'] = SDXLPruningConfig(
        strategy=SDXLPruningStrategy.CONSERVATIVE,
        conditioner_sparsity=0.08,
        diffusion_model_sparsity=0.12,
        vae_sparsity=0.03,
        target_memory_gb=7.5,
        max_quality_loss=0.03,
        enable_quantization=True,
        enable_compilation=False,
        adaptive_pruning=True,
        soft_pruning=True
    )
    
    # Balanced preset - good balance of size and quality
    presets['sdxl_balanced'] = SDXLPruningConfig(
        strategy=SDXLPruningStrategy.BALANCED,
        conditioner_sparsity=0.15,
        diffusion_model_sparsity=0.18,
        vae_sparsity=0.08,
        target_memory_gb=5.5,
        max_quality_loss=0.08,
        enable_quantization=True,
        enable_compilation=False,
        adaptive_pruning=True,
        soft_pruning=True
    )
    
    # Quality preset - optimized for maximum quality
    presets['sdxl_quality'] = SDXLPruningConfig(
        strategy=SDXLPruningStrategy.CONSERVATIVE,
        conditioner_sparsity=0.05,
        diffusion_model_sparsity=0.06,
        vae_sparsity=0.02,
        target_memory_gb=8.5,
        max_quality_loss=0.02,
        enable_quantization=True,
        enable_compilation=True,
        adaptive_pruning=True,
        soft_pruning=True
    )
    
    # Aggressive preset - maximum size reduction
    presets['sdxl_aggressive'] = SDXLPruningConfig(
        strategy=SDXLPruningStrategy.AGGRESSIVE,
        conditioner_sparsity=0.25,
        diffusion_model_sparsity=0.30,
        vae_sparsity=0.15,
        target_memory_gb=3.5,
        max_quality_loss=0.15,
        enable_quantization=True,
        enable_compilation=True,
        adaptive_pruning=True,
        soft_pruning=False
    )
    
    # Memory-optimized preset - for low-memory systems
    presets['sdxl_memory'] = SDXLPruningConfig(
        strategy=SDXLPruningStrategy.AGGRESSIVE,
        conditioner_sparsity=0.30,
        diffusion_model_sparsity=0.35,
        vae_sparsity=0.20,
        target_memory_gb=2.5,
        max_quality_loss=0.20,
        enable_quantization=True,
        enable_compilation=True,
        adaptive_pruning=True,
        soft_pruning=False
    )
    
    # 6GB VRAM preset - for 6GB VRAM systems with native 1024x1024 resolution
    presets['sdxl_6gb_vram'] = SDXLPruningConfig(
        strategy=SDXLPruningStrategy.BALANCED,
        conditioner_sparsity=0.35,
        diffusion_model_sparsity=0.40,
        vae_sparsity=0.25,
        target_memory_gb=5.5,
        max_quality_loss=0.15,
        enable_quantization=True,
        enable_compilation=True,
        enable_memory_optimization=True,
        enable_inference_optimization=True,
        adaptive_pruning=True,
        soft_pruning=True,
        model_dtype="float16",
        use_mixed_precision=True
    )
    
    # Aggressive 6GB VRAM preset - for 6GB VRAM with more aggressive optimization
    presets['sdxl_6gb_aggressive'] = SDXLPruningConfig(
        strategy=SDXLPruningStrategy.AGGRESSIVE,
        conditioner_sparsity=0.45,
        diffusion_model_sparsity=0.50,
        vae_sparsity=0.30,
        target_memory_gb=5.0,
        max_quality_loss=0.20,
        enable_quantization=True,
        enable_compilation=True,
        enable_memory_optimization=True,
        enable_inference_optimization=True,
        adaptive_pruning=True,
        soft_pruning=False,
        model_dtype="float16",
        use_mixed_precision=True
    )
    
    # Ultra-quality preset - for maximum quality with minimal pruning
    presets['sdxl_ultra_quality'] = SDXLPruningConfig(
        strategy=SDXLPruningStrategy.CONSERVATIVE,
        conditioner_sparsity=0.03,
        diffusion_model_sparsity=0.04,
        vae_sparsity=0.01,
        target_memory_gb=9.0,
        max_quality_loss=0.01,
        enable_quantization=True,
        enable_compilation=True,
        adaptive_pruning=True,
        soft_pruning=True
    )
    
    return presets


def get_sdxl_preset_descriptions() -> Dict[str, str]:
    """Get descriptions for SDXL pruning presets."""
    return {
        'sdxl_conservative': '🎯 CONSERVATIVE: Maximum quality preservation with minimal pruning. 8% conditioner, 12% diffusion, 3% VAE. Best for production use.',
        'sdxl_balanced': '⚖️ BALANCED: Good balance of size reduction and quality. 15% conditioner, 18% diffusion, 8% VAE. Recommended for most use cases.',
        'sdxl_quality': '💎 QUALITY: Optimized for maximum quality with quantization and compilation. 5% conditioner, 6% diffusion, 2% VAE. Best for quality-critical applications.',
        'sdxl_aggressive': '🚀 AGGRESSIVE: Maximum size reduction with acceptable quality loss. 25% conditioner, 30% diffusion, 15% VAE. Good for storage-constrained environments.',
        'sdxl_memory': '💾 MEMORY: Optimized for low-memory systems. 30% conditioner, 35% diffusion, 20% VAE. Significant size reduction with quality trade-offs.',
        'sdxl_6gb_vram': '🔥 6GB VRAM: Optimized for 6GB VRAM systems with native 1024x1024 resolution. 35% conditioner, 40% diffusion, 25% VAE. Good quality with FP16.',
        'sdxl_6gb_aggressive': '⚡ 6GB AGGRESSIVE: More aggressive optimization for 6GB VRAM. 45% conditioner, 50% diffusion, 30% VAE. Better compression with acceptable quality loss.',
        'sdxl_ultra_quality': '👑 ULTRA-QUALITY: Maximum quality with minimal pruning. 3% conditioner, 4% diffusion, 1% VAE. For applications where quality is paramount.'
    }


def optimize_sdxl_config_for_memory(target_memory_gb: float, current_memory_gb: float) -> SDXLPruningConfig:
    """Optimize SDXL configuration for target memory usage."""
    reduction_ratio = target_memory_gb / current_memory_gb
    
    if reduction_ratio > 0.8:
        # Small reduction - use conservative approach
        return create_sdxl_presets()['sdxl_conservative']
    elif reduction_ratio > 0.6:
        # Medium reduction - use balanced approach
        return create_sdxl_presets()['sdxl_balanced']
    elif reduction_ratio > 0.4:
        # Large reduction - use aggressive approach
        return create_sdxl_presets()['sdxl_aggressive']
    else:
        # Very large reduction - use memory optimized approach
        return create_sdxl_presets()['sdxl_memory']


def validate_sdxl_config(config: SDXLPruningConfig) -> List[str]:
    """Validate SDXL pruning configuration and return list of warnings/errors."""
    issues = []
    
    # Check sparsity values
    if config.conditioner_sparsity > 0.5:
        issues.append("Conditioner sparsity > 50% may severely impact text understanding")
    if config.diffusion_model_sparsity > 0.5:
        issues.append("Diffusion model sparsity > 50% may severely impact image generation")
    if config.vae_sparsity > 0.3:
        issues.append("VAE sparsity > 30% may cause generation artifacts")
    
    # Check quality loss threshold
    if config.max_quality_loss > 0.3:
        issues.append("Max quality loss > 30% may result in poor model performance")
    
    # Check target memory
    if config.target_memory_gb < 1.0:
        issues.append("Target memory < 1GB may be too aggressive for SDXL models")
    
    # Check magnitude threshold
    if config.magnitude_threshold <= 0:
        issues.append("Magnitude threshold must be positive")
    
    return issues


def get_sdxl_component_info() -> Dict[str, Dict[str, Any]]:
    """Get information about SDXL model components."""
    return {
        'conditioner': {
            'description': 'Text encoder/conditioner that processes text prompts',
            'importance': 'High - critical for text understanding',
            'typical_size': '~1.2B parameters',
            'pruning_impact': 'High - affects prompt following ability',
            'recommended_sparsity': '0.05-0.15 (5-15%)'
        },
        'diffusion_model': {
            'description': 'Main diffusion model that generates images',
            'importance': 'Critical - core image generation component',
            'typical_size': '~2.6B parameters',
            'pruning_impact': 'Very High - directly affects image quality',
            'recommended_sparsity': '0.06-0.18 (6-18%)'
        },
        'vae': {
            'description': 'Variational Autoencoder for encoding/decoding images',
            'importance': 'High - affects image reconstruction quality',
            'typical_size': '~83M parameters',
            'pruning_impact': 'High - can cause artifacts if over-pruned',
            'recommended_sparsity': '0.02-0.08 (2-8%)'
        }
    }


def create_custom_sdxl_config(
    conditioner_sparsity: float = 0.15,
    diffusion_model_sparsity: float = 0.18,
    vae_sparsity: float = 0.08,
    target_memory_gb: float = 5.5,
    max_quality_loss: float = 0.08,
    enable_quantization: bool = True,
    enable_compilation: bool = False
) -> SDXLPruningConfig:
    """Create a custom SDXL configuration with specified parameters."""
    return SDXLPruningConfig(
        strategy=SDXLPruningStrategy.CUSTOM,
        conditioner_sparsity=conditioner_sparsity,
        diffusion_model_sparsity=diffusion_model_sparsity,
        vae_sparsity=vae_sparsity,
        target_memory_gb=target_memory_gb,
        max_quality_loss=max_quality_loss,
        enable_quantization=enable_quantization,
        enable_compilation=enable_compilation,
        adaptive_pruning=True,
        soft_pruning=True
    )
