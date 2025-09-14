"""
Quantization Technique
======================

Conservative quantization that preserves model functionality while
achieving significant size reduction.
"""

import time
import torch
from typing import Dict, Any
from safetensors import safe_open
from safetensors.torch import save_file

from .base import CompressionTechnique
from ..config.compression_config import CompressionConfig


class QuantizationTechnique(CompressionTechnique):
    """
    Conservative quantization technique that preserves model functionality.
    
    This technique focuses on:
    1. Safe quantization with proper scaling
    2. Preservation of critical weight distributions
    3. Minimal quality impact
    """
    
    def __init__(self, config: CompressionConfig):
        super().__init__(config)
        self.technique_name = "quantization"
    
    def compress(self, input_path: str, output_path: str, 
                 technique_config: Dict[str, Any]) -> Dict[str, Any]:
        """Apply conservative quantization to the model using batch processing."""
        start_time = time.time()
        
        # Validate configuration
        if not self.validate_config(technique_config):
            raise ValueError("Invalid quantization configuration")
        
        quantization_type = technique_config.get('type', 'float16')
        preserve_critical = technique_config.get('preserve_critical', True)
        critical_threshold = technique_config.get('critical_threshold', 0.1)
        
        self.logger.info(f"       Applying {quantization_type} quantization with batch processing...")
        self.logger.info(f"       Preserve critical weights: {preserve_critical}")
        
        try:
            # Load and process model using batch processing
            quantized_tensors = {}
            total_tensors = 0
            quantized_count = 0
            preserved_count = 0
            
            with safe_open(input_path, framework='pt', device='cpu') as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    total_tensors += 1
                    
                    # Check if tensor should be preserved
                    if preserve_critical and self._is_critical_tensor(tensor, critical_threshold):
                        quantized_tensors[key] = tensor
                        preserved_count += 1
                        continue
                    
                    # Apply quantization
                    if tensor.dtype in [torch.float32, torch.float16]:
                        if quantization_type == 'int8':
                            quantized, scale, zero_point = self._quantize_to_int8_safe(tensor)
                            quantized_tensors[f"{key}.scale"] = scale
                            quantized_tensors[f"{key}.zero_point"] = zero_point
                            quantized_tensors[key] = quantized
                        elif quantization_type == 'float16':
                            quantized_tensors[key] = tensor.to(torch.float16)
                        else:
                            quantized_tensors[key] = tensor
                        
                        quantized_count += 1
                    else:
                        quantized_tensors[key] = tensor
            
            # Save quantized model
            save_file(quantized_tensors, output_path)
            
            # Calculate results
            processing_time = time.time() - start_time
            results = self._calculate_compression_metrics(input_path, output_path, processing_time)
            
            # Add technique-specific metrics
            results.update({
                'quantization_type': quantization_type,
                'total_tensors': total_tensors,
                'quantized_tensors': quantized_count,
                'preserved_tensors': preserved_count,
                'quality_impact': self._estimate_quality_impact(quantization_type, quantized_count, total_tensors)
            })
            
            self._log_compression_results(results)
            self.logger.info(f"       Quantized {quantized_count}/{total_tensors} tensors")
            self.logger.info(f"       Preserved {preserved_count} critical tensors")
            
            return results
            
        except Exception as e:
            self.logger.error(f"       Quantization failed: {e}")
            raise
    
    def compress_batch(self, batch_tensors: Dict[str, torch.Tensor], 
                      technique_config: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Compress a batch of tensors efficiently."""
        quantization_type = technique_config.get('type', 'float16')
        preserve_critical = technique_config.get('preserve_critical', True)
        critical_threshold = technique_config.get('critical_threshold', 0.1)
        
        processed_tensors = {}
        
        for key, tensor in batch_tensors.items():
            # Check if tensor should be preserved
            if preserve_critical and self._is_critical_tensor(tensor, critical_threshold):
                processed_tensors[key] = tensor
                continue
            
            # Apply quantization
            if tensor.dtype in [torch.float32, torch.float16]:
                if quantization_type == 'int8':
                    quantized, scale, zero_point = self._quantize_to_int8_safe(tensor)
                    processed_tensors[f"{key}.scale"] = scale
                    processed_tensors[f"{key}.zero_point"] = zero_point
                    processed_tensors[key] = quantized
                elif quantization_type == 'float16':
                    processed_tensors[key] = tensor.to(torch.float16)
                else:
                    processed_tensors[key] = tensor
            else:
                processed_tensors[key] = tensor
        
        return processed_tensors
    
    def compress_tensor(self, tensor: torch.Tensor, technique_config: Dict[str, Any]) -> torch.Tensor:
        """Compress a single tensor."""
        quantization_type = technique_config.get('type', 'float16')
        preserve_critical = technique_config.get('preserve_critical', True)
        critical_threshold = technique_config.get('critical_threshold', 0.1)
        
        # Check if tensor should be preserved
        if preserve_critical and self._is_critical_tensor(tensor, critical_threshold):
            return tensor
        
        # Apply quantization
        if tensor.dtype in [torch.float32, torch.float16]:
            if quantization_type == 'float16':
                return tensor.to(torch.float16)
            elif quantization_type == 'int8':
                # For single tensor, return as-is (scale/zero_point handled in batch)
                return tensor
            else:
                return tensor
        else:
            return tensor
    
    def _is_critical_tensor(self, tensor: torch.Tensor, threshold: float) -> bool:
        """Determine if a tensor is critical and should be preserved."""
        if tensor.numel() == 0:
            return False
        
        # Check tensor magnitude
        magnitude = torch.norm(tensor).item()
        
        # Check variance only if tensor has enough elements
        variance = 0.0
        if tensor.numel() > 1:
            try:
                variance = torch.var(tensor).item()
            except RuntimeError:
                # Handle case where variance calculation fails
                variance = 0.0
        
        # Critical tensors have high magnitude or high variance
        return magnitude > threshold or variance > threshold
    
    def _quantize_to_int8_safe(self, tensor: torch.Tensor) -> tuple:
        """Safely quantize tensor to INT8 with proper scaling."""
        tensor_min = tensor.min()
        tensor_max = tensor.max()
        
        if tensor_max == tensor_min:
            # All values are the same
            quantized = torch.zeros_like(tensor, dtype=torch.uint8)
            scale = torch.tensor(1.0, dtype=torch.float32)
            zero_point = torch.tensor(0.0, dtype=torch.float32)
        else:
            # Calculate scale and zero point
            scale = (tensor_max - tensor_min) / 255.0
            zero_point = -tensor_min / scale
            
            # Quantize with clamping
            quantized = torch.round(tensor / scale + zero_point).clamp(0, 255)
            quantized = quantized.to(torch.uint8)
        
        return quantized, scale.to(torch.float32), zero_point.to(torch.float32)
    
    def _estimate_quality_impact(self, quantization_type: str, quantized_count: int, total_tensors: int) -> float:
        """Estimate quality impact of quantization."""
        base_impact = {
            'float16': 0.98,  # Minimal impact
            'int8': 0.95,     # Some impact but generally safe
            'int4': 0.85      # Higher impact
        }.get(quantization_type, 0.90)
        
        # Adjust based on how many tensors were quantized
        quantization_ratio = quantized_count / total_tensors if total_tensors > 0 else 0
        adjusted_impact = base_impact * (0.5 + 0.5 * quantization_ratio)
        
        return min(1.0, adjusted_impact)
    
    def get_description(self) -> str:
        """Get description of quantization technique."""
        return "Conservative quantization that preserves model functionality while reducing size"
    
    def get_supported_configs(self) -> Dict[str, Any]:
        """Get supported configuration options."""
        return {
            'type': {
                'type': str,
                'options': ['float16', 'int8', 'int4'],
                'default': 'float16',
                'description': 'Quantization type'
            },
            'preserve_critical': {
                'type': bool,
                'default': True,
                'description': 'Whether to preserve critical tensors'
            },
            'critical_threshold': {
                'type': float,
                'default': 0.1,
                'description': 'Threshold for determining critical tensors'
            }
        }
    
    def get_quality_impact(self) -> float:
        """Get estimated quality impact of quantization."""
        return 0.95  # Generally high quality preservation
