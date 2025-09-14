"""
Configuration management for Qwen-Image pruning system.
All configuration logic consolidated in one place.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


class PruningStrategy(Enum):
    """Enumeration of available pruning strategies."""
    STRUCTURED = "structured"
    UNSTRUCTURED = "unstructured"
    PROGRESSIVE = "progressive"
    HYBRID = "hybrid"


class PruningMethod(Enum):
    """Enumeration of pruning methods."""
    MAGNITUDE = "magnitude"
    GRADIENT = "gradient"
    ACTIVATION = "activation"
    TAYLOR = "taylor"
    SNIP = "snip"
    GRASP = "grasp"


@dataclass
class PruningConfig:
    """Configuration for model pruning operations."""
    
    # Strategy selection
    strategy: PruningStrategy = PruningStrategy.HYBRID
    method: PruningMethod = PruningMethod.MAGNITUDE
    
    # Structured pruning
    text_encoder_layers_to_remove: List[int] = field(default_factory=list)
    transformer_layers_to_remove: List[int] = field(default_factory=list)
    attention_heads_to_remove: Dict[int, List[int]] = field(default_factory=dict)
    
    # Unstructured pruning
    text_encoder_sparsity: float = 0.0
    transformer_sparsity: float = 0.0
    vae_sparsity: float = 0.0
    
    # Progressive pruning
    progressive_steps: int = 5
    evaluation_interval: int = 1
    
    # Pruning criteria
    magnitude_threshold: float = 0.01
    gradient_based: bool = False
    activation_based: bool = False
    
    # Memory targets
    target_memory_gb: float = 4.0
    max_quality_loss: float = 0.1
    
    # Advanced options
    preserve_important_heads: bool = True
    preserve_important_layers: bool = True
    adaptive_pruning: bool = False
    fine_tune_after_pruning: bool = False
    preserve_architecture: bool = True  # Ensure model architecture is preserved during pruning
    
    # Data type options
    model_dtype: str = "float32"  # Default to float32 instead of aggressive float16
    use_mixed_precision: bool = False  # Allow mixed precision if needed
    
    # Additional optimization options
    enable_quantization: bool = False
    enable_compilation: bool = False
    enable_memory_optimization: bool = True
    enable_inference_optimization: bool = True
    quantization_type: str = "dynamic"  # "dynamic", "static", "mixed_precision", "bfloat16"
    compilation_method: str = "trace"  # "trace", "script"
    enable_gradient_checkpointing: bool = False
    enable_attention_optimization: bool = True
    enable_fast_math: bool = True
    enable_module_fusion: bool = False
    
    # Testing options
    run_diffusers_test: bool = False
    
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
    def from_dict(cls, data: Dict[str, Any]) -> 'PruningConfig':
        """Create config from dictionary."""
        # Convert enum values back
        if 'strategy' in data:
            data['strategy'] = PruningStrategy(data['strategy'])
        if 'method' in data:
            data['method'] = PruningMethod(data['method'])
        return cls(**data)


def create_pruning_presets() -> Dict[str, PruningConfig]:
    """Create predefined pruning presets."""
    presets = {}
    
    # Conservative preset - minimal pruning
    presets['conservative'] = PruningConfig(
        strategy=PruningStrategy.STRUCTURED,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[],
        transformer_layers_to_remove=[],
        attention_heads_to_remove={},
        text_encoder_sparsity=0.1,
        transformer_sparsity=0.1,
        vae_sparsity=0.05,
        target_memory_gb=8.0,
        max_quality_loss=0.05
    )
    
    # SDXL-optimized presets for better accuracy preservation
    presets['sdxl_conservative'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[],
        transformer_layers_to_remove=[],
        attention_heads_to_remove={},
        text_encoder_sparsity=0.08,  # Reduced for conditioner
        transformer_sparsity=0.12,   # Reduced for model/diffusion_model
        vae_sparsity=0.03,           # Very conservative for first_stage_model
        target_memory_gb=7.5,
        max_quality_loss=0.03,       # Much lower quality loss threshold
        preserve_architecture=True,
        enable_quantization=True,
        quantization_type="dynamic"
    )
    
    presets['sdxl_balanced'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[1, 3],  # Conservative layer removal
        transformer_layers_to_remove=[2, 4],
        attention_heads_to_remove={0: [1], 1: [2]},  # Minimal attention head removal
        text_encoder_sparsity=0.15,
        transformer_sparsity=0.18,
        vae_sparsity=0.08,
        target_memory_gb=5.5,
        max_quality_loss=0.08,
        preserve_architecture=True,
        enable_quantization=True,
        quantization_type="dynamic"
    )
    
    presets['sdxl_quality'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[],
        transformer_layers_to_remove=[],
        attention_heads_to_remove={},
        text_encoder_sparsity=0.05,  # Very conservative
        transformer_sparsity=0.06,   # Very conservative
        vae_sparsity=0.02,           # Minimal VAE pruning
        target_memory_gb=8.5,
        max_quality_loss=0.02,       # Minimal quality loss
        preserve_architecture=True,
        enable_quantization=True,
        enable_compilation=True,
        quantization_type="dynamic",
        compilation_method="trace"
    )
    
    # Balanced preset - moderate pruning
    presets['balanced'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[2, 4],
        transformer_layers_to_remove=[1, 3],
        attention_heads_to_remove={0: [2, 4], 1: [1, 3]},
        text_encoder_sparsity=0.2,
        transformer_sparsity=0.25,
        vae_sparsity=0.1,
        target_memory_gb=6.0,
        max_quality_loss=0.1
    )
    
    # Aggressive preset - maximum pruning
    presets['aggressive'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[1, 2, 4, 6],
        transformer_layers_to_remove=[0, 2, 4, 6],
        attention_heads_to_remove={0: [1, 2, 4], 1: [0, 2, 3], 2: [1, 3, 4]},
        text_encoder_sparsity=0.4,
        transformer_sparsity=0.5,
        vae_sparsity=0.2,
        target_memory_gb=4.0,
        max_quality_loss=0.15
    )
    
    # Memory-optimized preset
    presets['memory_optimized'] = PruningConfig(
        strategy=PruningStrategy.UNSTRUCTURED,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[],
        transformer_layers_to_remove=[],
        attention_heads_to_remove={},
        text_encoder_sparsity=0.6,
        transformer_sparsity=0.7,
        vae_sparsity=0.3,
        target_memory_gb=2.0,
        max_quality_loss=0.2
    )
    
    # Progressive preset
    presets['progressive'] = PruningConfig(
        strategy=PruningStrategy.PROGRESSIVE,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[1, 3, 5],
        transformer_layers_to_remove=[0, 2, 4],
        attention_heads_to_remove={0: [1, 2], 1: [0, 3]},
        text_encoder_sparsity=0.3,
        transformer_sparsity=0.35,
        vae_sparsity=0.15,
        progressive_steps=8,
        evaluation_interval=2,
        target_memory_gb=5.0,
        max_quality_loss=0.12
    )
    
    # Optimized preset - includes additional optimizations
    presets['optimized'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[2, 4],
        transformer_layers_to_remove=[1, 3],
        attention_heads_to_remove={0: [2, 4], 1: [1, 3]},
        text_encoder_sparsity=0.25,
        transformer_sparsity=0.3,
        vae_sparsity=0.15,
        target_memory_gb=4.0,
        max_quality_loss=0.1,
        enable_quantization=True,
        enable_compilation=True,
        enable_memory_optimization=True,
        enable_inference_optimization=True,
        quantization_type="dynamic",
        compilation_method="trace",
        enable_attention_optimization=True,
        enable_fast_math=True
    )
    
    # Ultra-optimized preset - maximum optimizations
    presets['ultra_optimized'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[1, 2, 4, 6],
        transformer_layers_to_remove=[0, 2, 4, 6],
        attention_heads_to_remove={0: [1, 2, 4], 1: [0, 2, 3], 2: [1, 3, 4]},
        text_encoder_sparsity=0.4,
        transformer_sparsity=0.5,
        vae_sparsity=0.2,
        target_memory_gb=2.0,
        max_quality_loss=0.15,
        enable_quantization=True,
        enable_compilation=True,
        enable_memory_optimization=True,
        enable_inference_optimization=True,
        quantization_type="mixed_precision",
        compilation_method="trace",
        enable_gradient_checkpointing=True,
        enable_attention_optimization=True,
        enable_fast_math=True,
        enable_module_fusion=True
    )
    
    # Enterprise high-performance preset - optimized for high-spec systems (1000GB+ RAM, RTX 4090+)
    presets['enterprise_high_performance'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[2, 4],  # Conservative layer removal
        transformer_layers_to_remove=[1, 3],   # Conservative layer removal
        attention_heads_to_remove={0: [2, 4], 1: [1, 3]},  # Conservative head removal
        text_encoder_sparsity=0.2,    # Moderate sparsity for quality preservation
        transformer_sparsity=0.25,    # Moderate sparsity for quality preservation
        vae_sparsity=0.1,             # Low VAE sparsity to preserve generation quality
        target_memory_gb=8.0,         # Higher target memory for high-spec systems
        max_quality_loss=0.08,        # Very low quality loss for enterprise use
        enable_quantization=True,
        enable_compilation=True,
        enable_memory_optimization=True,
        enable_inference_optimization=True,
        quantization_type="dynamic",  # Dynamic quantization for better quality
        compilation_method="trace",
        enable_gradient_checkpointing=False,  # Disabled for high-memory systems
        enable_attention_optimization=True,
        enable_fast_math=True,
        enable_module_fusion=True,
        model_dtype="float16",        # Use float16 for better performance on high-spec systems
        use_mixed_precision=True,     # Enable mixed precision
        preserve_architecture=True,   # Ensure architecture preservation
        adaptive_pruning=True,        # Enable adaptive pruning for better results
        fine_tune_after_pruning=True  # Enable fine-tuning for optimal quality
    )
    
    # Ultra-enterprise preset - optimized for EXTREME high-spec systems (386GB RAM, 64-core EPYC, RTX 4090)
    presets['ultra_enterprise'] = PruningConfig(
        strategy=PruningStrategy.HYBRID,
        method=PruningMethod.MAGNITUDE,
        text_encoder_layers_to_remove=[1, 3],  # Minimal layer removal for maximum quality
        transformer_layers_to_remove=[2],      # Minimal layer removal for maximum quality
        attention_heads_to_remove={0: [2], 1: [1]},  # Minimal head removal for maximum quality
        text_encoder_sparsity=0.15,   # Very conservative sparsity for maximum quality
        transformer_sparsity=0.18,    # Very conservative sparsity for maximum quality
        vae_sparsity=0.05,            # Minimal VAE sparsity to preserve generation quality
        target_memory_gb=12.0,        # Very high target memory for ultra-spec systems
        max_quality_loss=0.05,        # Ultra-low quality loss for enterprise use
        enable_quantization=True,
        enable_compilation=True,
        enable_memory_optimization=True,
        enable_inference_optimization=True,
        quantization_type="dynamic",  # Dynamic quantization for maximum quality
        compilation_method="trace",
        enable_gradient_checkpointing=False,  # Disabled for ultra-high-memory systems
        enable_attention_optimization=True,
        enable_fast_math=True,
        enable_module_fusion=True,
        model_dtype="float16",        # Use float16 for maximum performance
        use_mixed_precision=True,     # Enable mixed precision
        preserve_architecture=True,   # Ensure architecture preservation
        adaptive_pruning=True,        # Enable adaptive pruning for optimal results
        fine_tune_after_pruning=True  # Enable fine-tuning for maximum quality
    )
    
    return presets


def get_preset_descriptions() -> Dict[str, str]:
    """Get descriptions for pruning presets."""
    return {
        'conservative': 'Minimal pruning with high quality preservation. Best for production use.',
        'sdxl_conservative': '🎯 SDXL-OPTIMIZED: Conservative pruning specifically tuned for SDXL models. Uses component-aware pruning with 8% conditioner, 12% diffusion model, 3% VAE sparsity. Maximum accuracy preservation.',
        'sdxl_balanced': '⚖️ SDXL-BALANCED: Balanced pruning for SDXL with moderate layer removal and component-aware sparsity. 15% conditioner, 18% diffusion model, 8% VAE. Good balance of size reduction and quality.',
        'sdxl_quality': '💎 SDXL-QUALITY: Ultra-conservative SDXL pruning for maximum quality preservation. Minimal sparsity (5% conditioner, 6% diffusion, 2% VAE) with quantization and compilation. Best for quality-critical applications.',
        'balanced': 'Moderate pruning balancing size reduction and quality. Good general purpose.',
        'aggressive': 'Maximum pruning for significant size reduction. May impact quality.',
        'memory_optimized': 'Optimized for minimal memory usage. Significant quality trade-offs.',
        'progressive': 'Step-by-step pruning with quality monitoring. Most controlled approach.',
        'optimized': 'Balanced pruning with additional optimizations (quantization, compilation). Best performance.',
        'ultra_optimized': 'Maximum pruning with all optimizations enabled. Extreme performance gains.',
        'enterprise_high_performance': 'Optimized for high-spec systems (1000GB+ RAM, RTX 4090+). Maximum performance with minimal quality loss. Uses 95% GPU memory and large batch sizes.',
        'ultra_enterprise': '🚀 ULTRA-ENTERPRISE: Optimized for EXTREME high-spec systems (386GB+ RAM, 64-core EPYC, 96GB VRAM). Maximum quality preservation with ultra-low 5% quality loss. Uses 99% GPU memory (95GB) and massive batch sizes up to 4096.'
    }


def optimize_config_for_target_memory(target_memory_gb: float, current_memory_gb: float) -> PruningConfig:
    """Optimize configuration for target memory usage."""
    reduction_ratio = target_memory_gb / current_memory_gb
    
    if reduction_ratio > 0.8:
        # Small reduction - use conservative approach
        return create_pruning_presets()['conservative']
    elif reduction_ratio > 0.6:
        # Medium reduction - use balanced approach
        return create_pruning_presets()['balanced']
    elif reduction_ratio > 0.4:
        # Large reduction - use aggressive approach
        return create_pruning_presets()['aggressive']
    else:
        # Very large reduction - use memory optimized approach
        return create_pruning_presets()['memory_optimized']


def validate_config(config: PruningConfig) -> List[str]:
    """Validate pruning configuration and return list of warnings/errors."""
    issues = []
    
    # Check sparsity values
    if config.text_encoder_sparsity > 0.8:
        issues.append("Text encoder sparsity > 80% may severely impact quality")
    if config.transformer_sparsity > 0.8:
        issues.append("Transformer sparsity > 80% may severely impact quality")
    if config.vae_sparsity > 0.5:
        issues.append("VAE sparsity > 50% may cause generation issues")
    
    # Check layer removal
    if len(config.text_encoder_layers_to_remove) > 4:
        issues.append("Removing > 4 text encoder layers may impact text understanding")
    if len(config.transformer_layers_to_remove) > 6:
        issues.append("Removing > 6 transformer layers may impact image generation")
    
    # Check quality loss threshold
    if config.max_quality_loss > 0.3:
        issues.append("Max quality loss > 30% may result in poor model performance")
    
    # Check target memory
    if config.target_memory_gb < 1.0:
        issues.append("Target memory < 1GB may be too aggressive")
    
    return issues
