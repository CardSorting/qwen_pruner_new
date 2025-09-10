"""
Qwen-Image Pruning System
========================

A modular, production-ready pruning system for the Qwen-Image model.
Provides structured and unstructured pruning capabilities with comprehensive
analysis and evaluation tools.

Modules:
- core: Base classes and interfaces
- analyzers: Model analysis and importance computation
- pruners: Structured and unstructured pruning implementations
- config: Configuration management
- utils: Utility functions and helpers
"""

from .core.base import BasePruner, BaseAnalyzer
from .core.types import PruningConfig, PruningMetrics, ModelAnalysis, PruningStrategy, PruningMethod
from .analyzers.model_analyzer import ModelAnalyzer
from .pruners.structured_pruner import StructuredPruner
from .pruners.unstructured_pruner import UnstructuredPruner
from .config.config_manager import ConfigManager
from .main.pruner import QwenModelPruner

__version__ = "1.0.0"
__author__ = "Qwen-Image Pruning Team"

__all__ = [
    "BasePruner",
    "BaseAnalyzer", 
    "PruningConfig",
    "PruningMetrics",
    "ModelAnalysis",
    "PruningStrategy",
    "PruningMethod",
    "ModelAnalyzer",
    "StructuredPruner",
    "UnstructuredPruner",
    "ConfigManager",
    "QwenModelPruner"
]
