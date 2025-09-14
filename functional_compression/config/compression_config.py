"""
Compression Configuration
========================

Configuration management for the functional compression system.
"""

from dataclasses import dataclass
from typing import Dict, List, Any, Optional
from .compression_step import CompressionStep


@dataclass
class CompressionConfig:
    """Configuration for compression operations."""
    quality_threshold: float = 0.95
    max_quality_degradation: float = 0.05
    memory_budget_gb: float = 4.0
    batch_size: int = 50
    max_parallel_steps: int = 2
    enable_rollback: bool = True
    verbose_logging: bool = True
    log_quality_metrics: bool = True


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
                "critical_threshold": 0.1
            },
            priority=1,
            required=True,
            quality_threshold=0.95
        )
    ]


def _get_moderate_plan(model_analysis: Dict[str, Any]) -> List[CompressionStep]:
    """Get moderate compression plan with balanced quality and compression."""
    return [
        CompressionStep(
            name="float16_quantization",
            technique="quantization",
            config={
                "type": "float16",
                "preserve_critical": True,
                "critical_threshold": 0.1
            },
            priority=1,
            required=True,
            quality_threshold=0.90
        ),
        CompressionStep(
            name="light_pruning",
            technique="pruning",
            config={
                "sparsity": 0.1,
                "preserve_critical": True
            },
            priority=2,
            required=False,
            quality_threshold=0.85
        )
    ]


def _get_aggressive_plan(model_analysis: Dict[str, Any]) -> List[CompressionStep]:
    """Get aggressive compression plan for maximum size reduction."""
    return [
        CompressionStep(
            name="int8_quantization",
            technique="quantization",
            config={
                "type": "int8",
                "preserve_critical": True,
                "critical_threshold": 0.05
            },
            priority=1,
            required=True,
            quality_threshold=0.85
        ),
        CompressionStep(
            name="moderate_pruning",
            technique="pruning",
            config={
                "sparsity": 0.2,
                "preserve_critical": True
            },
            priority=2,
            required=False,
            quality_threshold=0.80
        ),
        CompressionStep(
            name="low_rank_decomposition",
            technique="low_rank",
            config={
                "rank_ratio": 0.5,
                "preserve_critical": True
            },
            priority=3,
            required=False,
            quality_threshold=0.75
        )
    ]