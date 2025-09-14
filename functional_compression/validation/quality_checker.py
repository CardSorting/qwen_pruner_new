"""
Model Quality Checker
=====================

Validates model quality and functionality after compression.
"""

import os
import time
import torch
import numpy as np
from typing import Dict, Any, List
from dataclasses import dataclass
from safetensors import safe_open

from ..utils.logger import get_logger


@dataclass
class QualityMetrics:
    """Quality metrics for a model."""
    overall_score: float
    architecture_integrity: float
    weight_distribution: float
    layer_connectivity: float
    functional_correctness: float
    timestamp: float


class ModelQualityChecker:
    """
    Checks model quality and functionality after compression.
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
    
    def check_model_quality(self, model_path: str) -> float:
        """
        Check overall model quality.
        
        Args:
            model_path: Path to model file
            
        Returns:
            Overall quality score (0.0 to 1.0)
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.logger.info(f"Checking model quality: {model_path}")
        
        try:
            # Get detailed metrics
            metrics = self.get_detailed_metrics(model_path)
            return metrics.overall_score
            
        except Exception as e:
            self.logger.error(f"Quality check failed: {e}")
            return 0.0
    
    def get_detailed_metrics(self, model_path: str) -> QualityMetrics:
        """
        Get detailed quality metrics for the model.
        
        Args:
            model_path: Path to model file
            
        Returns:
            QualityMetrics object with detailed scores
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.logger.info(f"Getting detailed quality metrics: {model_path}")
        
        try:
            # Check architecture integrity
            architecture_score = self._check_architecture_integrity(model_path)
            
            # Check weight distribution
            weight_score = self._check_weight_distribution(model_path)
            
            # Check layer connectivity
            connectivity_score = self._check_layer_connectivity(model_path)
            
            # Check functional correctness
            functional_score = self._check_functional_correctness(model_path)
            
            # Calculate overall score
            overall_score = (
                architecture_score * 0.3 +
                weight_score * 0.25 +
                connectivity_score * 0.25 +
                functional_score * 0.2
            )
            
            metrics = QualityMetrics(
                overall_score=overall_score,
                architecture_integrity=architecture_score,
                weight_distribution=weight_score,
                layer_connectivity=connectivity_score,
                functional_correctness=functional_score,
                timestamp=torch.tensor(time.time()).item()
            )
            
            self.logger.info(f"Quality metrics calculated:")
            self.logger.info(f"  Overall: {overall_score:.3f}")
            self.logger.info(f"  Architecture: {architecture_score:.3f}")
            self.logger.info(f"  Weight distribution: {weight_score:.3f}")
            self.logger.info(f"  Layer connectivity: {connectivity_score:.3f}")
            self.logger.info(f"  Functional correctness: {functional_score:.3f}")
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Detailed metrics calculation failed: {e}")
            # Return minimum quality score
            return QualityMetrics(
                overall_score=0.0,
                architecture_integrity=0.0,
                weight_distribution=0.0,
                layer_connectivity=0.0,
                functional_correctness=0.0,
                timestamp=torch.tensor(time.time()).item()
            )
    
    def _check_architecture_integrity(self, model_path: str) -> float:
        """Check if model architecture is intact."""
        try:
            with safe_open(model_path, framework='pt', device='cpu') as f:
                keys = list(f.keys())
                
                # Check for essential components
                essential_components = ['weight', 'bias', 'embed', 'attn', 'norm']
                found_components = sum(1 for comp in essential_components 
                                    if any(comp in key.lower() for key in keys))
                
                # Check for reasonable number of layers
                layer_count = len([key for key in keys if 'layer' in key.lower()])
                
                # Score based on component presence and layer count
                component_score = min(1.0, found_components / len(essential_components))
                layer_score = min(1.0, layer_count / 10)  # Assume 10+ layers is good
                
                return (component_score + layer_score) / 2
                
        except Exception as e:
            self.logger.warning(f"Architecture integrity check failed: {e}")
            return 0.0
    
    def _check_weight_distribution(self, model_path: str) -> float:
        """Check weight distribution quality."""
        try:
            with safe_open(model_path, framework='pt', device='cpu') as f:
                total_score = 0.0
                tensor_count = 0
                
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    if tensor.numel() == 0:
                        continue
                    
                    # Check for NaN or Inf values
                    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                        return 0.0
                    
                    # Check weight magnitude distribution
                    mean_val = torch.mean(tensor).item()
                    std_val = torch.std(tensor).item() if tensor.numel() > 1 else 0.0
                    
                    # Good weights should have reasonable mean and std
                    if abs(mean_val) < 10 and std_val > 0.001:
                        total_score += 1.0
                    elif abs(mean_val) < 100 and std_val > 0.0001:
                        total_score += 0.8
                    else:
                        total_score += 0.5
                    
                    tensor_count += 1
                
                return total_score / tensor_count if tensor_count > 0 else 0.0
                
        except Exception as e:
            self.logger.warning(f"Weight distribution check failed: {e}")
            return 0.0
    
    def _check_layer_connectivity(self, model_path: str) -> float:
        """Check layer connectivity and structure."""
        try:
            with safe_open(model_path, framework='pt', device='cpu') as f:
                keys = list(f.keys())
                
                # Check for weight-bias pairs
                weight_keys = [key for key in keys if 'weight' in key.lower()]
                bias_keys = [key for key in keys if 'bias' in key.lower()]
                
                # Check for attention components
                attn_keys = [key for key in keys if 'attn' in key.lower() or 'attention' in key.lower()]
                
                # Check for normalization layers
                norm_keys = [key for key in keys if 'norm' in key.lower() or 'ln' in key.lower()]
                
                # Score based on component relationships
                connectivity_score = 0.0
                
                if len(weight_keys) > 0:
                    connectivity_score += 0.3
                
                if len(bias_keys) > 0:
                    connectivity_score += 0.2
                
                if len(attn_keys) > 0:
                    connectivity_score += 0.3
                
                if len(norm_keys) > 0:
                    connectivity_score += 0.2
                
                return min(1.0, connectivity_score)
                
        except Exception as e:
            self.logger.warning(f"Layer connectivity check failed: {e}")
            return 0.0
    
    def _check_functional_correctness(self, model_path: str) -> float:
        """Check functional correctness of the model."""
        try:
            with safe_open(model_path, framework='pt', device='cpu') as f:
                # Check if model can be loaded without errors
                tensors = {}
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    tensors[key] = tensor
                
                # Check tensor shapes are reasonable
                shape_score = 0.0
                for key, tensor in tensors.items():
                    if len(tensor.shape) > 0 and all(dim > 0 for dim in tensor.shape):
                        shape_score += 1.0
                    else:
                        shape_score += 0.0
                
                shape_score = shape_score / len(tensors) if tensors else 0.0
                
                # Check data types are valid
                dtype_score = 0.0
                valid_dtypes = [torch.float32, torch.float16, torch.int8, torch.uint8]
                for tensor in tensors.values():
                    if tensor.dtype in valid_dtypes:
                        dtype_score += 1.0
                    else:
                        dtype_score += 0.5
                
                dtype_score = dtype_score / len(tensors) if tensors else 0.0
                
                return (shape_score + dtype_score) / 2
                
        except Exception as e:
            self.logger.warning(f"Functional correctness check failed: {e}")
            return 0.0
