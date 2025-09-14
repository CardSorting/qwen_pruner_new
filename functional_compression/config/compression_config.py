"""
Compression Configuration
=========================

Configuration system for the functional compression pipeline with
conservative, quality-preserving settings.
"""

from dataclasses import dataclass
from typing import Dict, List, Any, Optional


@dataclass
class CompressionStep:
    """Configuration for a single compression step."""
    
    name: str
    technique: str
    config: Dict[str, Any]
    priority: int = 0
    required: bool = True
    quality_threshold: float = 0.95


@dataclass
class CompressionConfig:
    """Configuration for the compression pipeline."""
    
    # Quality settings
    quality_threshold: float = 0.95
    max_quality_degradation: float = 0.05
    
    # Memory settings
    memory_budget_gb: float = 8.0
    batch_size: int = 50
    
    # Processing settings
    max_parallel_steps: int = 2
    enable_rollback: bool = True
    
    # Logging settings
    verbose_logging: bool = True
    log_quality_metrics: bool = True


def get_compression_plan(level: str, model_analysis: Dict[str, Any]) -> List[CompressionStep]:
    """
    Get compression plan based on level and model analysis.
    
    Args:
        level: Compression level (conservative, moderate, aggressive)
        model_analysis: Analysis of the model structure
        
    Returns:
        List of compression steps to execute
    """
    
    if level == "conservative":
        return _get_conservative_plan(model_analysis)
    elif level == "moderate":
        return _get_moderate_plan(model_analysis)
    elif level == "aggressive":
        return _get_aggressive_plan(model_analysis)
    else:
        raise ValueError(f"Unknown compression level: {level}")


def _get_conservative_plan(model_analysis: Dict[str, Any]) -> List[CompressionStep]:
    """Get conservative compression plan that prioritizes quality."""
    return [
        CompressionStep(
            name="float16_quantization",
            technique="quantization",
            config={
                "type": "float16",
                "preserve_critical": True,
                "critical_threshold": 0.05
            },
            priority=1,
            required=True,
            quality_threshold=0.98
        ),
        CompressionStep(
            name="conservative_pruning",
            technique="pruning",
            config={
                "method": "magnitude",
                "sparsity_ratio": 0.1,
                "preserve_architecture": True,
                "min_layer_size": 0.5
            },
            priority=2,
            required=False,
            quality_threshold=0.95
        )
    ]


def _get_moderate_plan(model_analysis: Dict[str, Any]) -> List[CompressionStep]:
    """Get moderate compression plan with balanced quality and compression."""
    return [
        CompressionStep(
            name="int8_quantization",
            technique="quantization",
            config={
                "type": "int8",
                "preserve_critical": True,
                "critical_threshold": 0.1
            },
            priority=1,
            required=True,
            quality_threshold=0.95
        ),
        CompressionStep(
            name="moderate_pruning",
            technique="pruning",
            config={
                "method": "magnitude",
                "sparsity_ratio": 0.2,
                "preserve_architecture": True,
                "min_layer_size": 0.3
            },
            priority=2,
            required=False,
            quality_threshold=0.92
        ),
        CompressionStep(
            name="selective_low_rank",
            technique="low_rank",
            config={
                "target_ratio": 0.8,
                "min_matrix_size": 1000,
                "preserve_critical_layers": True
            },
            priority=3,
            required=False,
            quality_threshold=0.90
        )
    ]


def _get_aggressive_plan(model_analysis: Dict[str, Any]) -> List[CompressionStep]:
    """Get aggressive compression plan with higher compression ratios."""
    return [
        CompressionStep(
            name="int8_quantization",
            technique="quantization",
            config={
                "type": "int8",
                "preserve_critical": True,
                "critical_threshold": 0.15
            },
            priority=1,
            required=True,
            quality_threshold=0.93
        ),
        CompressionStep(
            name="aggressive_pruning",
            technique="pruning",
            config={
                "method": "magnitude",
                "sparsity_ratio": 0.3,
                "preserve_architecture": True,
                "min_layer_size": 0.2
            },
            priority=2,
            required=False,
            quality_threshold=0.88
        ),
        CompressionStep(
            name="low_rank_decomposition",
            technique="low_rank",
            config={
                "target_ratio": 0.6,
                "min_matrix_size": 500,
                "preserve_critical_layers": True
            },
            priority=3,
            required=False,
            quality_threshold=0.85
        ),
        CompressionStep(
            name="knowledge_distillation",
            technique="knowledge_distillation",
            config={
                "distillation_ratio": 0.8,
                "preserve_architecture": True,
                "temperature": 3.0
            },
            priority=4,
            required=False,
            quality_threshold=0.82
        )
    ]


def get_default_config() -> CompressionConfig:
    """Get default compression configuration."""
    return CompressionConfig()


def get_config_for_level(level: str) -> CompressionConfig:
    """Get configuration optimized for specific compression level."""
    if level == "conservative":
        return CompressionConfig(
            quality_threshold=0.98,
            max_quality_degradation=0.02,
            memory_budget_gb=4.0
        )
    elif level == "moderate":
        return CompressionConfig(
            quality_threshold=0.95,
            max_quality_degradation=0.05,
            memory_budget_gb=6.0
        )
    elif level == "aggressive":
        return CompressionConfig(
            quality_threshold=0.90,
            max_quality_degradation=0.10,
            memory_budget_gb=8.0
        )
    else:
        return get_default_config()
