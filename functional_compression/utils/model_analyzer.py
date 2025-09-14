"""
Model Analyzer
==============

Analyzes model structure to inform compression strategy.
"""

import os
from typing import Dict, Any, List
from safetensors import safe_open

from .logger import get_logger


class ModelAnalyzer:
    """
    Analyzes model structure and characteristics.
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
    
    def analyze_model(self, model_path: str) -> Dict[str, Any]:
        """
        Analyze model structure and characteristics.
        
        Args:
            model_path: Path to model file
            
        Returns:
            Dictionary with analysis results
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.logger.info(f"Analyzing model: {model_path}")
        
        analysis = {
            'model_path': model_path,
            'total_size_mb': os.path.getsize(model_path) / (1024 * 1024),
            'total_tensors': 0,
            'tensor_info': [],
            'architecture_type': 'unknown',
            'compression_recommendations': []
        }
        
        try:
            with safe_open(model_path, framework='pt', device='cpu') as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    tensor_info = self._analyze_tensor(key, tensor)
                    analysis['tensor_info'].append(tensor_info)
                    analysis['total_tensors'] += 1
            
            # Analyze architecture
            analysis['architecture_type'] = self._detect_architecture(analysis['tensor_info'])
            
            # Generate recommendations
            analysis['compression_recommendations'] = self._generate_recommendations(analysis)
            
            self.logger.info(f"Analysis completed:")
            self.logger.info(f"  Total tensors: {analysis['total_tensors']}")
            self.logger.info(f"  Total size: {analysis['total_size_mb']:.2f} MB")
            self.logger.info(f"  Architecture: {analysis['architecture_type']}")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Model analysis failed: {e}")
            raise
    
    def _analyze_tensor(self, name: str, tensor) -> Dict[str, Any]:
        """Analyze individual tensor."""
        import torch
        
        return {
            'name': name,
            'shape': list(tensor.shape),
            'dtype': str(tensor.dtype),
            'size_mb': tensor.numel() * tensor.element_size() / (1024 * 1024),
            'numel': tensor.numel(),
            'is_2d': len(tensor.shape) == 2,
            'is_4d': len(tensor.shape) == 4,
            'is_embedding': 'embed' in name.lower(),
            'is_attention': 'attn' in name.lower() or 'attention' in name.lower(),
            'is_layer_norm': 'norm' in name.lower() or 'ln' in name.lower(),
            'magnitude': float(torch.norm(tensor).item()) if tensor.numel() > 0 else 0.0,
            'variance': float(torch.var(tensor).item()) if tensor.numel() > 1 else 0.0
        }
    
    def _detect_architecture(self, tensor_info: List[Dict[str, Any]]) -> str:
        """Detect model architecture type."""
        # Simple heuristics for architecture detection
        embedding_count = sum(1 for t in tensor_info if t['is_embedding'])
        attention_count = sum(1 for t in tensor_info if t['is_attention'])
        layer_norm_count = sum(1 for t in tensor_info if t['is_layer_norm'])
        
        if embedding_count > 0 and attention_count > 0:
            return 'transformer'
        elif attention_count > 0:
            return 'attention_based'
        elif embedding_count > 0:
            return 'embedding_based'
        else:
            return 'unknown'
    
    def _generate_recommendations(self, analysis: Dict[str, Any]) -> List[str]:
        """Generate compression recommendations based on analysis."""
        recommendations = []
        
        # Analyze tensor types
        tensor_info = analysis['tensor_info']
        float32_count = sum(1 for t in tensor_info if t['dtype'] == 'torch.float32')
        float16_count = sum(1 for t in tensor_info if t['dtype'] == 'torch.float16')
        
        if float32_count > float16_count:
            recommendations.append("Consider quantization to float16 for significant size reduction")
        
        # Analyze tensor sizes
        large_tensors = [t for t in tensor_info if t['size_mb'] > 10]
        if large_tensors:
            recommendations.append(f"Found {len(large_tensors)} large tensors - consider low-rank decomposition")
        
        # Analyze 2D tensors for low-rank
        matrix_tensors = [t for t in tensor_info if t['is_2d'] and min(t['shape']) > 100]
        if matrix_tensors:
            recommendations.append(f"Found {len(matrix_tensors)} large matrices suitable for low-rank decomposition")
        
        # Analyze sparsity potential
        low_variance_tensors = [t for t in tensor_info if t['variance'] < 0.01]
        if low_variance_tensors:
            recommendations.append(f"Found {len(low_variance_tensors)} tensors with low variance - consider pruning")
        
        return recommendations
