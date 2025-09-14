#!/usr/bin/env python3
"""
Graceful Pruner - A more adaptive and assumption-free approach to model pruning.

This module provides a graceful pruning system that doesn't make assumptions
about model structure and adapts to whatever model it encounters.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import copy
from logger import LoggerMixin
from config import PruningConfig, PruningStrategy
from pruning_types import PruningResult, PruningMetrics


class GracefulPruner(LoggerMixin):
    """
    A graceful pruner that adapts to any model structure without making assumptions.
    """
    
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def prune_model(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """
        Prune a model using graceful, adaptive methods.
        """
        self.log_info("Starting graceful model pruning...")
        
        try:
            # First, understand what we're working with
            model_analysis = self._analyze_model_structure(model)
            self.log_info(f"Model analysis: {model_analysis['summary']}")
            
            # Create a copy for pruning
            pruned_model = copy.deepcopy(model)
            pruned_model.eval()
            
            # Apply adaptive pruning based on what we found
            pruning_stats = self._apply_adaptive_pruning(pruned_model, config, model_analysis)
            
            # Calculate metrics
            metrics = self._calculate_pruning_metrics(model, pruned_model, pruning_stats)
            
            return PruningResult(
                success=True,
                pruned_model=pruned_model,
                metrics=metrics,
                pruning_stats=pruning_stats
            )
            
        except Exception as e:
            self.log_error(f"Graceful pruning failed: {e}")
            return PruningResult(
                success=False,
                pruned_model=None,
                metrics=None,
                pruning_stats={}
            )
    
    def _analyze_model_structure(self, model: torch.nn.Module) -> Dict[str, Any]:
        """
        Analyze the model structure without making assumptions.
        """
        analysis = {
            'model_type': self._detect_model_type(model),
            'components': self._discover_components(model),
            'parameter_distribution': self._analyze_parameter_distribution(model),
            'architecture_patterns': self._detect_architecture_patterns(model)
        }
        
        # Create a summary
        analysis['summary'] = self._create_analysis_summary(analysis)
        
        return analysis
    
    def _detect_model_type(self, model: torch.nn.Module) -> str:
        """Detect model type without assumptions."""
        model_class = type(model).__name__.lower()
        
        # Get parameter names to understand structure
        param_names = [name for name, _ in model.named_parameters()]
        
        # Analyze patterns
        if any('diffusion' in name.lower() for name in param_names):
            return 'diffusion'
        elif any('transformer' in name.lower() for name in param_names):
            return 'transformer'
        elif any('vision' in name.lower() or 'image' in name.lower() for name in param_names):
            return 'vision'
        elif any('language' in name.lower() or 'text' in name.lower() for name in param_names):
            return 'language'
        elif 'qwen' in model_class:
            return 'qwen'
        else:
            return 'generic'
    
    def _discover_components(self, model: torch.nn.Module) -> Dict[str, Dict[str, Any]]:
        """Discover all significant components in the model."""
        components = {}
        
        for name, module in model.named_modules():
            param_count = sum(p.numel() for p in module.parameters())
            
            # Only consider significant components
            if param_count > 1000:
                depth = len(name.split('.'))
                if depth <= 3:  # Top-level to third-level modules
                    components[name] = {
                        'module': module,
                        'param_count': param_count,
                        'depth': depth,
                        'module_type': type(module).__name__,
                        'param_shapes': [p.shape for p in module.parameters() if p.numel() > 0]
                    }
        
        return components
    
    def _analyze_parameter_distribution(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Analyze how parameters are distributed across the model."""
        total_params = 0
        param_stats = {}
        
        for name, param in model.named_parameters():
            param_count = param.numel()
            total_params += param_count
            
            # Group by parameter characteristics
            shape_key = str(param.shape)
            if shape_key not in param_stats:
                param_stats[shape_key] = {'count': 0, 'total_params': 0, 'examples': []}
            
            param_stats[shape_key]['count'] += 1
            param_stats[shape_key]['total_params'] += param_count
            param_stats[shape_key]['examples'].append(name)
        
        # Calculate percentages
        for shape_key in param_stats:
            param_stats[shape_key]['percentage'] = (
                param_stats[shape_key]['total_params'] / total_params * 100
            )
        
        return {
            'total_params': total_params,
            'param_stats': param_stats,
            'unique_shapes': len(param_stats)
        }
    
    def _detect_architecture_patterns(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Detect common architecture patterns."""
        patterns = {
            'has_attention': False,
            'has_embeddings': False,
            'has_conv_layers': False,
            'has_linear_layers': False,
            'has_normalization': False,
            'layer_counts': {}
        }
        
        for name, module in model.named_modules():
            module_type = type(module).__name__.lower()
            
            # Detect patterns
            if 'attention' in name.lower() or 'attn' in name.lower():
                patterns['has_attention'] = True
            if 'embed' in name.lower():
                patterns['has_embeddings'] = True
            if 'conv' in module_type:
                patterns['has_conv_layers'] = True
            if 'linear' in module_type:
                patterns['has_linear_layers'] = True
            if 'norm' in module_type or 'batch' in module_type:
                patterns['has_normalization'] = True
            
            # Count layer types
            if module_type in patterns['layer_counts']:
                patterns['layer_counts'][module_type] += 1
            else:
                patterns['layer_counts'][module_type] = 1
        
        return patterns
    
    def _create_analysis_summary(self, analysis: Dict[str, Any]) -> str:
        """Create a human-readable summary of the analysis."""
        summary_parts = []
        
        summary_parts.append(f"Model type: {analysis['model_type']}")
        summary_parts.append(f"Components: {len(analysis['components'])}")
        summary_parts.append(f"Total parameters: {analysis['parameter_distribution']['total_params']:,}")
        summary_parts.append(f"Unique parameter shapes: {analysis['parameter_distribution']['unique_shapes']}")
        
        patterns = analysis['architecture_patterns']
        pattern_parts = []
        if patterns['has_attention']:
            pattern_parts.append("attention")
        if patterns['has_embeddings']:
            pattern_parts.append("embeddings")
        if patterns['has_conv_layers']:
            pattern_parts.append("convolution")
        if patterns['has_linear_layers']:
            pattern_parts.append("linear")
        
        if pattern_parts:
            summary_parts.append(f"Architecture patterns: {', '.join(pattern_parts)}")
        
        return " | ".join(summary_parts)
    
    def _apply_adaptive_pruning(self, model: torch.nn.Module, config: PruningConfig, 
                              analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Apply pruning based on the model analysis."""
        pruning_stats = {
            'method_used': 'adaptive',
            'components_pruned': [],
            'total_params_before': sum(p.numel() for p in model.parameters()),
            'total_params_after': 0,
            'pruning_details': {}
        }
        
        # Disable gradients
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        
        # Apply pruning based on strategy
        if config.strategy == PruningStrategy.UNSTRUCTURED:
            self._apply_unstructured_adaptive_pruning(model, config, analysis, pruning_stats)
        elif config.strategy == PruningStrategy.STRUCTURED:
            self._apply_structured_adaptive_pruning(model, config, analysis, pruning_stats)
        elif config.strategy == PruningStrategy.HYBRID:
            self._apply_hybrid_adaptive_pruning(model, config, analysis, pruning_stats)
        else:
            self._apply_general_adaptive_pruning(model, config, analysis, pruning_stats)
        
        pruning_stats['total_params_after'] = sum(p.numel() for p in model.parameters())
        
        return pruning_stats
    
    def _apply_unstructured_adaptive_pruning(self, model: torch.nn.Module, config: PruningConfig,
                                           analysis: Dict[str, Any], stats: Dict[str, Any]):
        """Apply unstructured pruning adaptively."""
        self.log_info("Applying adaptive unstructured pruning...")
        
        # Find the most significant parameters to prune
        significant_params = self._find_significant_parameters(model, analysis)
        
        total_pruned = 0
        for component_name, params in significant_params.items():
            if params:
                pruned_count = self._prune_parameters_by_magnitude(
                    params, config.magnitude_threshold
                )
                total_pruned += pruned_count
                stats['components_pruned'].append(component_name)
                stats['pruning_details'][component_name] = {
                    'method': 'magnitude_based',
                    'params_pruned': pruned_count
                }
                self.log_info(f"Pruned {pruned_count} parameters from {component_name}")
        
        stats['pruning_details']['total_pruned'] = total_pruned
    
    def _apply_structured_adaptive_pruning(self, model: torch.nn.Module, config: PruningConfig,
                                         analysis: Dict[str, Any], stats: Dict[str, Any]):
        """Apply structured pruning adaptively."""
        self.log_info("Applying adaptive structured pruning...")
        
        # Find components that can be structured pruned
        prunable_components = self._find_prunable_components(model, analysis)
        
        total_pruned = 0
        for component_name, component_info in prunable_components.items():
            pruned_count = self._prune_component_adaptively(
                component_info, config
            )
            total_pruned += pruned_count
            stats['components_pruned'].append(component_name)
            stats['pruning_details'][component_name] = {
                'method': 'structured',
                'params_pruned': pruned_count
            }
            self.log_info(f"Structured pruning: {pruned_count} parameters from {component_name}")
        
        stats['pruning_details']['total_pruned'] = total_pruned
    
    def _apply_hybrid_adaptive_pruning(self, model: torch.nn.Module, config: PruningConfig,
                                     analysis: Dict[str, Any], stats: Dict[str, Any]):
        """Apply hybrid pruning adaptively."""
        self.log_info("Applying adaptive hybrid pruning...")
        
        # Combine structured and unstructured approaches
        self._apply_structured_adaptive_pruning(model, config, analysis, stats)
        self._apply_unstructured_adaptive_pruning(model, config, analysis, stats)
    
    def _apply_general_adaptive_pruning(self, model: torch.nn.Module, config: PruningConfig,
                                      analysis: Dict[str, Any], stats: Dict[str, Any]):
        """Apply general adaptive pruning when strategy is not specified."""
        self.log_info("Applying general adaptive pruning...")
        
        # Use a conservative magnitude-based approach
        all_params = list(model.parameters())
        total_pruned = 0
        
        for param in all_params:
            if param.dim() > 1:  # Only prune multi-dimensional parameters
                pruned_count = self._prune_parameters_by_magnitude(
                    [param], config.magnitude_threshold
                )
                total_pruned += pruned_count
        
        stats['components_pruned'].append('general')
        stats['pruning_details']['general'] = {
            'method': 'magnitude_based',
            'params_pruned': total_pruned
        }
        
        self.log_info(f"General pruning: {total_pruned} parameters")
    
    def _find_significant_parameters(self, model: torch.nn.Module, 
                                   analysis: Dict[str, Any]) -> Dict[str, List[torch.Tensor]]:
        """Find the most significant parameters for pruning."""
        significant_params = {}
        
        # Group parameters by component
        for name, module in analysis['components'].items():
            params = [p for p in module.parameters() if p.numel() > 100]
            if params:
                significant_params[name] = params
        
        return significant_params
    
    def _find_prunable_components(self, model: torch.nn.Module, 
                                analysis: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Find components that can be structured pruned."""
        prunable = {}
        
        for name, component_info in analysis['components'].items():
            # Look for components with multiple layers or repeated structures
            if (component_info['param_count'] > 10000 and 
                len(component_info['param_shapes']) > 1):
                prunable[name] = component_info
        
        return prunable
    
    def _prune_parameters_by_magnitude(self, params: List[torch.Tensor], 
                                     threshold: float) -> int:
        """Prune parameters based on magnitude threshold."""
        total_pruned = 0
        
        for param in params:
            if param.dim() > 1:
                # Create mask for parameters below threshold
                mask = param.abs() > threshold
                pruned_count = (~mask).sum().item()
                
                # Apply mask
                param.data *= mask.float()
                total_pruned += pruned_count
        
        return total_pruned
    
    def _prune_component_adaptively(self, component_info: Dict[str, Any], 
                                  config: PruningConfig) -> int:
        """Prune a component using adaptive methods."""
        module = component_info['module']
        total_pruned = 0
        
        # Apply magnitude-based pruning to the component
        for param in module.parameters():
            if param.dim() > 1:
                pruned_count = self._prune_parameters_by_magnitude(
                    [param], config.magnitude_threshold
                )
                total_pruned += pruned_count
        
        return total_pruned
    
    def _calculate_pruning_metrics(self, original_model: torch.nn.Module, 
                                 pruned_model: torch.nn.Module, 
                                 pruning_stats: Dict[str, Any]) -> PruningMetrics:
        """Calculate pruning metrics."""
        original_params = sum(p.numel() for p in original_model.parameters())
        pruned_params = sum(p.numel() for p in pruned_model.parameters())
        
        # Count non-zero parameters in pruned model
        non_zero_params = sum((p != 0).sum().item() for p in pruned_model.parameters())
        
        parameter_reduction = (original_params - non_zero_params) / original_params if original_params > 0 else 0.0
        size_reduction = (original_params - pruned_params) / original_params if original_params > 0 else 0.0
        
        return PruningMetrics(
            parameter_reduction=parameter_reduction,
            size_reduction=size_reduction,
            memory_savings_gb=0.0,  # Would need actual memory measurement
            quality_score=0.0,  # Would need quality evaluation
            sparsity_achieved=parameter_reduction,
            compression_ratio=1.0 / (1.0 - parameter_reduction) if parameter_reduction > 0 else 1.0
        )
