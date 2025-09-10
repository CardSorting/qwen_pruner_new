"""
Type definitions and data structures for the Qwen-Image pruning system.
All types consolidated in one place for easy reference.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union, Tuple
import torch
from enum import Enum


@dataclass
class PruningMetrics:
    """Metrics for evaluating pruned models."""
    
    # Model size metrics
    original_parameters: int
    pruned_parameters: int
    parameter_reduction: float
    
    # Memory metrics
    original_memory_gb: float
    pruned_memory_gb: float
    memory_reduction: float
    
    # Performance metrics
    inference_time_seconds: float
    memory_peak_gb: float
    quality_score: float
    
    # Pruning details
    layers_removed: int
    attention_heads_removed: int
    sparsity_applied: float
    
    # Additional metrics
    flops_reduction: float = 0.0
    energy_efficiency: float = 0.0
    throughput_improvement: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            'original_parameters': self.original_parameters,
            'pruned_parameters': self.pruned_parameters,
            'parameter_reduction': self.parameter_reduction,
            'original_memory_gb': self.original_memory_gb,
            'pruned_memory_gb': self.pruned_memory_gb,
            'memory_reduction': self.memory_reduction,
            'inference_time_seconds': self.inference_time_seconds,
            'memory_peak_gb': self.memory_peak_gb,
            'quality_score': self.quality_score,
            'layers_removed': self.layers_removed,
            'attention_heads_removed': self.attention_heads_removed,
            'sparsity_applied': self.sparsity_applied,
            'flops_reduction': self.flops_reduction,
            'energy_efficiency': self.energy_efficiency,
            'throughput_improvement': self.throughput_improvement
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PruningMetrics':
        """Create metrics from dictionary."""
        return cls(**data)


@dataclass
class ModelAnalysis:
    """Results of model structure analysis."""
    
    # Component information
    text_encoder: Dict[str, Any]
    transformer: Dict[str, Any]
    vae: Dict[str, Any]
    
    # Overall metrics
    total_parameters: int
    memory_usage: Dict[str, float]
    
    # Analysis results
    attention_patterns: Dict[str, List[float]]
    layer_importance: Dict[str, List[float]]
    
    # Pruning recommendations
    recommended_layers_to_remove: Dict[str, List[int]]
    recommended_heads_to_remove: Dict[str, Dict[int, List[int]]]
    recommended_sparsity: Dict[str, float]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert analysis to dictionary."""
        return {
            'text_encoder': self.text_encoder,
            'transformer': self.transformer,
            'vae': self.vae,
            'total_parameters': self.total_parameters,
            'memory_usage': self.memory_usage,
            'attention_patterns': self.attention_patterns,
            'layer_importance': self.layer_importance,
            'recommended_layers_to_remove': self.recommended_layers_to_remove,
            'recommended_heads_to_remove': self.recommended_heads_to_remove,
            'recommended_sparsity': self.recommended_sparsity
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelAnalysis':
        """Create analysis from dictionary."""
        return cls(**data)


@dataclass
class PruningResult:
    """Result of a pruning operation."""
    
    success: bool
    pruned_model: Optional[torch.nn.Module] = None
    metrics: Optional[PruningMetrics] = None
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    saved_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            'success': self.success,
            'pruned_model': None,  # Can't serialize model
            'metrics': self.metrics.to_dict() if self.metrics else None,
            'error_message': self.error_message,
            'saved_path': self.saved_path,
            'warnings': self.warnings
        }


@dataclass
class LayerInfo:
    """Information about a model layer."""
    
    name: str
    layer_type: str
    parameters: int
    importance_score: float
    can_prune: bool
    dependencies: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert layer info to dictionary."""
        return {
            'name': self.name,
            'layer_type': self.layer_type,
            'parameters': self.parameters,
            'importance_score': self.importance_score,
            'can_prune': self.can_prune,
            'dependencies': self.dependencies
        }


@dataclass
class AttentionHeadInfo:
    """Information about an attention head."""
    
    layer_idx: int
    head_idx: int
    importance_score: float
    attention_pattern: Optional[torch.Tensor] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert head info to dictionary."""
        return {
            'layer_idx': self.layer_idx,
            'head_idx': self.head_idx,
            'importance_score': self.importance_score,
            'attention_pattern': self.attention_pattern.tolist() if self.attention_pattern is not None else None
        }


@dataclass
class ProgressiveStepResult:
    """Result of a progressive pruning step."""
    
    step: int
    success: bool
    pruned_model: Optional[torch.nn.Module] = None
    metrics: Optional[PruningMetrics] = None
    quality_score: float = 0.0
    should_continue: bool = True
    reason: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert step result to dictionary."""
        return {
            'step': self.step,
            'success': self.success,
            'pruned_model': None,  # Can't serialize model
            'metrics': self.metrics.to_dict() if self.metrics else None,
            'quality_score': self.quality_score,
            'should_continue': self.should_continue,
            'reason': self.reason
        }


@dataclass
class QualityEvaluationResult:
    """Result of model quality evaluation."""
    
    overall_score: float
    component_scores: Dict[str, float]
    metrics: Dict[str, Any]
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert evaluation result to dictionary."""
        return {
            'overall_score': self.overall_score,
            'component_scores': self.component_scores,
            'metrics': self.metrics,
            'recommendations': self.recommendations
        }


@dataclass
class MemoryUsageInfo:
    """Information about model memory usage."""
    
    total_memory_gb: float
    component_memory: Dict[str, float]
    peak_memory_gb: float
    memory_efficiency: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert memory info to dictionary."""
        return {
            'total_memory_gb': self.total_memory_gb,
            'component_memory': self.component_memory,
            'peak_memory_gb': self.peak_memory_gb,
            'memory_efficiency': self.memory_efficiency
        }
