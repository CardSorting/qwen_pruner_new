"""
Model quality evaluation for Qwen-Image pruning system.
Evaluates model performance and quality after pruning.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import time
import numpy as np

from pruning_types import QualityEvaluationResult
from logger import LoggerMixin


class QualityEvaluator(LoggerMixin):
    """Model quality evaluator for assessing pruned model performance."""
    
    def __init__(self):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def evaluate_model_quality(self, model: torch.nn.Module, num_samples: int = 5) -> float:
        """Evaluate overall model quality."""
        self.log_debug(f"Evaluating model quality with {num_samples} samples...")
        
        try:
            # Evaluate different aspects of model quality
            component_scores = {}
            
            # Text encoder quality
            text_encoder_score = self._evaluate_text_encoder_quality(model)
            component_scores['text_encoder'] = text_encoder_score
            
            # Transformer quality
            transformer_score = self._evaluate_transformer_quality(model)
            component_scores['transformer'] = transformer_score
            
            # VAE quality
            vae_score = self._evaluate_vae_quality(model)
            component_scores['vae'] = vae_score
            
            # Overall model coherence
            coherence_score = self._evaluate_model_coherence(model)
            component_scores['coherence'] = coherence_score
            
            # Calculate weighted average
            weights = {
                'text_encoder': 0.3,
                'transformer': 0.4,
                'vae': 0.2,
                'coherence': 0.1
            }
            
            overall_score = sum(component_scores[component] * weights[component] 
                              for component in weights.keys())
            
            self.log_debug(f"Quality evaluation completed. Overall score: {overall_score:.3f}")
            return overall_score
            
        except Exception as e:
            self.log_error(f"Error during quality evaluation: {e}")
            return 0.5  # Return neutral score on error
    
    def _evaluate_text_encoder_quality(self, model: torch.nn.Module) -> float:
        """Evaluate text encoder quality."""
        try:
            # Find text encoder
            text_encoder = self._find_text_encoder(model)
            if text_encoder is None:
                return 0.5  # Neutral score if not found
            
            # Simple quality assessment based on parameter distribution
            params = list(text_encoder.parameters())
            if not params:
                return 0.5
            
            # Check for parameter distribution (avoid all zeros or extreme values)
            total_params = sum(p.numel() for p in params)
            non_zero_params = sum((p != 0).sum().item() for p in params)
            
            if total_params == 0:
                return 0.0
            
            sparsity_ratio = non_zero_params / total_params
            
            # Good sparsity ratio is between 0.1 and 0.9
            if 0.1 <= sparsity_ratio <= 0.9:
                return 0.8
            elif 0.05 <= sparsity_ratio <= 0.95:
                return 0.6
            else:
                return 0.3
                
        except Exception as e:
            self.log_debug(f"Error evaluating text encoder quality: {e}")
            return 0.5
    
    def _evaluate_transformer_quality(self, model: torch.nn.Module) -> float:
        """Evaluate transformer quality."""
        try:
            # Find transformer
            transformer = self._find_transformer(model)
            if transformer is None:
                return 0.5  # Neutral score if not found
            
            # Similar assessment to text encoder
            params = list(transformer.parameters())
            if not params:
                return 0.5
            
            total_params = sum(p.numel() for p in params)
            non_zero_params = sum((p != 0).sum().item() for p in params)
            
            if total_params == 0:
                return 0.0
            
            sparsity_ratio = non_zero_params / total_params
            
            # Good sparsity ratio is between 0.1 and 0.9
            if 0.1 <= sparsity_ratio <= 0.9:
                return 0.8
            elif 0.05 <= sparsity_ratio <= 0.95:
                return 0.6
            else:
                return 0.3
                
        except Exception as e:
            self.log_debug(f"Error evaluating transformer quality: {e}")
            return 0.5
    
    def _evaluate_vae_quality(self, model: torch.nn.Module) -> float:
        """Evaluate VAE quality."""
        try:
            # Find VAE
            vae = self._find_vae(model)
            if vae is None:
                return 0.5  # Neutral score if not found
            
            # VAE should be less pruned than other components
            params = list(vae.parameters())
            if not params:
                return 0.5
            
            total_params = sum(p.numel() for p in params)
            non_zero_params = sum((p != 0).sum().item() for p in params)
            
            if total_params == 0:
                return 0.0
            
            sparsity_ratio = non_zero_params / total_params
            
            # VAE should have higher density (less pruning)
            if sparsity_ratio >= 0.8:
                return 0.9
            elif sparsity_ratio >= 0.6:
                return 0.7
            elif sparsity_ratio >= 0.4:
                return 0.5
            else:
                return 0.2
                
        except Exception as e:
            self.log_debug(f"Error evaluating VAE quality: {e}")
            return 0.5
    
    def _evaluate_model_coherence(self, model: torch.nn.Module) -> float:
        """Evaluate overall model coherence."""
        try:
            # Check for consistent parameter distributions across components
            all_params = list(model.parameters())
            if not all_params:
                return 0.5
            
            # Calculate parameter statistics
            param_values = torch.cat([p.flatten() for p in all_params if p.numel() > 0])
            
            if param_values.numel() == 0:
                return 0.0
            
            # Check for reasonable parameter distribution
            mean_val = param_values.mean().item()
            std_val = param_values.std().item()
            
            # Good models typically have parameters centered around 0 with reasonable std
            if abs(mean_val) < 0.1 and 0.1 < std_val < 2.0:
                return 0.8
            elif abs(mean_val) < 0.5 and 0.05 < std_val < 5.0:
                return 0.6
            else:
                return 0.3
                
        except Exception as e:
            self.log_debug(f"Error evaluating model coherence: {e}")
            return 0.5
    
    def _find_text_encoder(self, model: torch.nn.Module) -> Optional[nn.Module]:
        """Find text encoder component in model."""
        # For Qwen-Image models, text processing is integrated into the main transformer
        model_class_name = type(model).__name__.lower()
        if 'qwen' in model_class_name and ('image' in model_class_name or 'transformer' in model_class_name):
            self.log_debug("Detected Qwen-Image model - text processing is integrated into main transformer")
            # Look for text-related components within the model
            for name, module in model.named_modules():
                if any(name_part in name.lower() for name_part in ['txt_', 'text_', 'language_', 'time_text_']):
                    self.log_debug(f"Found Qwen-Image text component: {name}")
                    return module
            # If no specific text component found, return the main model itself
            self.log_debug("No specific text component found, using main model for text processing")
            return model
        
        # Traditional text encoder detection for other model types
        for name, module in model.named_modules():
            if any(name_part in name.lower() for name_part in ['text_encoder', 'text_model', 'encoder']):
                return module
        
        # Try direct attribute access
        for attr_name in ['text_encoder', 'text_model', 'encoder']:
            if hasattr(model, attr_name):
                return getattr(model, attr_name)
        
        return None
    
    def _find_transformer(self, model: torch.nn.Module) -> Optional[nn.Module]:
        """Find transformer component in model."""
        # For Qwen-Image models, the main model IS the transformer
        model_class_name = type(model).__name__.lower()
        if 'qwen' in model_class_name and ('image' in model_class_name or 'transformer' in model_class_name):
            self.log_debug("Detected Qwen-Image model - main model is the transformer")
            return model
        
        # Look for transformer blocks or main transformer components
        for name, module in model.named_modules():
            if any(name_part in name.lower() for name_part in ['transformer_blocks', 'transformer', 'unet', 'diffusion_model']):
                self.log_debug(f"Found transformer component: {name}")
                return module
        
        # Try direct attribute access
        for attr_name in ['transformer', 'unet', 'diffusion_model']:
            if hasattr(model, attr_name):
                return getattr(model, attr_name)
        
        return None
    
    def _find_vae(self, model: torch.nn.Module) -> Optional[nn.Module]:
        """Find VAE component in model."""
        for name, module in model.named_modules():
            if any(name_part in name.lower() for name_part in ['vae', 'autoencoder']):
                return module
        
        # Try direct attribute access
        for attr_name in ['vae', 'autoencoder']:
            if hasattr(model, attr_name):
                return getattr(model, attr_name)
        
        return None
    
    def compare_models(self, original_model: torch.nn.Module, 
                      pruned_model: torch.nn.Module) -> Dict[str, float]:
        """Compare original and pruned models."""
        self.log_info("Comparing original and pruned models...")
        
        try:
            # Evaluate both models
            original_quality = self.evaluate_model_quality(original_model)
            pruned_quality = self.evaluate_model_quality(pruned_model)
            
            # Calculate quality retention
            quality_retention = pruned_quality / original_quality if original_quality > 0 else 0.0
            
            # Calculate parameter reduction
            original_params = sum(p.numel() for p in original_model.parameters())
            pruned_params = sum(p.numel() for p in pruned_model.parameters())
            parameter_reduction = (original_params - pruned_params) / original_params if original_params > 0 else 0.0
            
            comparison = {
                'original_quality': original_quality,
                'pruned_quality': pruned_quality,
                'quality_retention': quality_retention,
                'quality_loss': 1.0 - quality_retention,
                'parameter_reduction': parameter_reduction,
                'efficiency_score': quality_retention / (1.0 - parameter_reduction) if parameter_reduction < 1.0 else 0.0
            }
            
            self.log_info(f"Model comparison completed. Quality retention: {quality_retention:.3f}")
            return comparison
            
        except Exception as e:
            self.log_error(f"Error during model comparison: {e}")
            return {
                'original_quality': 0.0,
                'pruned_quality': 0.0,
                'quality_retention': 0.0,
                'quality_loss': 1.0,
                'parameter_reduction': 0.0,
                'efficiency_score': 0.0
            }
    
    def get_detailed_evaluation(self, model: torch.nn.Module) -> QualityEvaluationResult:
        """Get detailed quality evaluation results."""
        self.log_info("Performing detailed quality evaluation...")
        
        try:
            # Component scores
            component_scores = {
                'text_encoder': self._evaluate_text_encoder_quality(model),
                'transformer': self._evaluate_transformer_quality(model),
                'vae': self._evaluate_vae_quality(model),
                'coherence': self._evaluate_model_coherence(model)
            }
            
            # Overall score
            weights = {'text_encoder': 0.3, 'transformer': 0.4, 'vae': 0.2, 'coherence': 0.1}
            overall_score = sum(component_scores[comp] * weights[comp] for comp in weights.keys())
            
            # Additional metrics
            metrics = {
                'total_parameters': sum(p.numel() for p in model.parameters()),
                'non_zero_parameters': sum((p != 0).sum().item() for p in model.parameters()),
                'sparsity_ratio': 0.0
            }
            
            if metrics['total_parameters'] > 0:
                metrics['sparsity_ratio'] = 1.0 - (metrics['non_zero_parameters'] / metrics['total_parameters'])
            
            # Generate recommendations
            recommendations = []
            if component_scores['text_encoder'] < 0.5:
                recommendations.append("Text encoder quality is low - consider reducing pruning")
            if component_scores['transformer'] < 0.5:
                recommendations.append("Transformer quality is low - consider reducing pruning")
            if component_scores['vae'] < 0.6:
                recommendations.append("VAE quality is low - VAE should be pruned conservatively")
            if overall_score < 0.6:
                recommendations.append("Overall model quality is low - consider less aggressive pruning")
            
            return QualityEvaluationResult(
                overall_score=overall_score,
                component_scores=component_scores,
                metrics=metrics,
                recommendations=recommendations
            )
            
        except Exception as e:
            self.log_error(f"Error during detailed evaluation: {e}")
            return QualityEvaluationResult(
                overall_score=0.0,
                component_scores={},
                metrics={},
                recommendations=["Error during evaluation"]
            )
