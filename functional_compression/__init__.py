"""
Functional Unified Compression System
====================================

A modular, production-ready compression system that preserves model functionality
while achieving significant size reduction through carefully orchestrated techniques.

Architecture:
- core/: Core compression pipeline and orchestration
- techniques/: Individual compression techniques (modular)
- validation/: Model validation and quality assurance
- utils/: Shared utilities and helpers
- config/: Configuration management
"""

__version__ = "1.0.0"
__author__ = "Qwen Pruner Team"

from .core.pipeline import FunctionalCompressionPipeline
from .core.orchestrator import CompressionOrchestrator
from .core.batch_processor import BatchProcessor
from .validation.quality_checker import ModelQualityChecker

__all__ = [
    "FunctionalCompressionPipeline",
    "CompressionOrchestrator",
    "BatchProcessor",
    "ModelQualityChecker"
]
