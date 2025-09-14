"""
Base Compression Technique
==========================

Abstract base class for all compression techniques.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import os

from ..utils.logger import get_logger
from ..config.compression_config import CompressionConfig


class CompressionTechnique(ABC):
    """
    Abstract base class for compression techniques.
    
    All compression techniques must implement this interface to ensure
    consistent behavior and quality monitoring.
    """
    
    def __init__(self, config: CompressionConfig):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
    
    @abstractmethod
    def compress(self, input_path: str, output_path: str, 
                 technique_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compress a model using this technique.
        
        Args:
            input_path: Path to input model
            output_path: Path for compressed model
            technique_config: Configuration specific to this technique
            
        Returns:
            Dictionary with compression results including:
            - compression_ratio: float
            - size_reduction_percent: float
            - original_size_mb: float
            - compressed_size_mb: float
            - processing_time: float
            - quality_impact: float (estimated)
        """
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Get a description of this compression technique."""
        pass
    
    @abstractmethod
    def get_supported_configs(self) -> Dict[str, Any]:
        """Get supported configuration options for this technique."""
        pass
    
    @abstractmethod
    def get_quality_impact(self) -> float:
        """
        Get estimated quality impact of this technique (0.0 to 1.0).
        
        Returns:
            Estimated quality preservation (1.0 = no impact, 0.0 = complete loss)
        """
        pass
    
    def validate_config(self, technique_config: Dict[str, Any]) -> bool:
        """
        Validate configuration for this technique.
        
        Args:
            technique_config: Configuration to validate
            
        Returns:
            True if configuration is valid, False otherwise
        """
        supported_configs = self.get_supported_configs()
        
        for key, value in technique_config.items():
            if key not in supported_configs:
                self.logger.warning(f"Unknown configuration key: {key}")
                return False
            
            expected_type = supported_configs[key].get('type')
            if expected_type and not isinstance(value, expected_type):
                self.logger.warning(f"Invalid type for {key}: expected {expected_type}, got {type(value)}")
                return False
        
        return True
    
    def _calculate_compression_metrics(self, input_path: str, output_path: str, 
                                     processing_time: float) -> Dict[str, float]:
        """Calculate standard compression metrics."""
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
        
        if not os.path.exists(output_path):
            raise FileNotFoundError(f"Output file not found: {output_path}")
        
        original_size_mb = os.path.getsize(input_path) / (1024 * 1024)
        compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        
        compression_ratio = original_size_mb / compressed_size_mb if compressed_size_mb > 0 else 1.0
        size_reduction_percent = (1 - compressed_size_mb / original_size_mb) * 100
        
        return {
            'original_size_mb': original_size_mb,
            'compressed_size_mb': compressed_size_mb,
            'compression_ratio': compression_ratio,
            'size_reduction_percent': size_reduction_percent,
            'processing_time': processing_time
        }
    
    def _log_compression_results(self, results: Dict[str, Any]):
        """Log compression results in a standardized format."""
        self.logger.info(f"       Compression results:")
        self.logger.info(f"         Original size: {results['original_size_mb']:.2f} MB")
        self.logger.info(f"         Compressed size: {results['compressed_size_mb']:.2f} MB")
        self.logger.info(f"         Compression ratio: {results['compression_ratio']:.2f}x")
        self.logger.info(f"         Size reduction: {results['size_reduction_percent']:.1f}%")
        self.logger.info(f"         Processing time: {results['processing_time']:.2f}s")
        if 'quality_impact' in results:
            self.logger.info(f"         Quality impact: {results['quality_impact']:.3f}")
