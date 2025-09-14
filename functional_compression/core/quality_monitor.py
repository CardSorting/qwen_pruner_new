"""
Quality Monitor
===============

Monitors model quality throughout the compression process to ensure
functionality is preserved.
"""

import os
import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from ..utils.logger import get_logger
from ..validation.quality_checker import ModelQualityChecker, QualityMetrics


class QualityMonitor:
    """
    Monitors model quality throughout compression process.
    """
    
    def __init__(self, quality_threshold: float = 0.95):
        self.quality_threshold = quality_threshold
        self.logger = get_logger(__name__)
        self.quality_checker = ModelQualityChecker()
        self.quality_history = []
        
        self.logger.info(f"Quality Monitor initialized with threshold: {quality_threshold}")
    
    def check_quality(self, model_path: str) -> float:
        """
        Check the quality of a model.
        
        Args:
            model_path: Path to model to check
            
        Returns:
            Overall quality score (0.0 to 1.0)
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.logger.info(f"       Checking model quality...")
        
        try:
            # Get detailed quality metrics
            metrics = self.quality_checker.get_detailed_metrics(model_path)
            
            # Store in history
            self.quality_history.append(metrics)
            
            self.logger.info(f"         Overall score: {metrics.overall_score:.3f}")
            self.logger.info(f"         Architecture integrity: {metrics.architecture_integrity:.3f}")
            self.logger.info(f"         Weight distribution: {metrics.weight_distribution:.3f}")
            self.logger.info(f"         Layer connectivity: {metrics.layer_connectivity:.3f}")
            self.logger.info(f"         Functional correctness: {metrics.functional_correctness:.3f}")
            
            return metrics.overall_score
            
        except Exception as e:
            self.logger.error(f"         Quality check failed: {e}")
            return 0.0
    
    def is_quality_acceptable(self, model_path: str) -> bool:
        """
        Check if model quality is above threshold.
        
        Args:
            model_path: Path to model to check
            
        Returns:
            True if quality is acceptable, False otherwise
        """
        quality_score = self.check_quality(model_path)
        return quality_score >= self.quality_threshold
    
    def get_quality_trend(self) -> List[float]:
        """Get the trend of quality scores over time."""
        return [metrics.overall_score for metrics in self.quality_history]
    
    def get_quality_degradation(self) -> float:
        """
        Calculate quality degradation from the first to last measurement.
        
        Returns:
            Quality degradation (positive means degradation)
        """
        if len(self.quality_history) < 2:
            return 0.0
        
        initial_quality = self.quality_history[0].overall_score
        final_quality = self.quality_history[-1].overall_score
        
        return initial_quality - final_quality
    
    def get_quality_report(self) -> Dict[str, Any]:
        """Get a comprehensive quality report."""
        if not self.quality_history:
            return {"error": "No quality measurements available"}
        
        latest = self.quality_history[-1]
        trend = self.get_quality_trend()
        degradation = self.get_quality_degradation()
        
        return {
            "latest_quality": latest.overall_score,
            "quality_threshold": self.quality_threshold,
            "is_acceptable": latest.overall_score >= self.quality_threshold,
            "quality_trend": trend,
            "quality_degradation": degradation,
            "total_measurements": len(self.quality_history),
            "detailed_metrics": {
                "architecture_integrity": latest.architecture_integrity,
                "weight_distribution": latest.weight_distribution,
                "layer_connectivity": latest.layer_connectivity,
                "functional_correctness": latest.functional_correctness
            }
        }
    
    def reset_history(self):
        """Reset quality measurement history."""
        self.quality_history.clear()
        self.logger.info("Quality history reset")
