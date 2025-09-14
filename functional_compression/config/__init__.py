"""
Configuration Management
========================

Configuration system for the functional compression pipeline.
"""

from .compression_config import CompressionConfig, get_compression_plan, get_config_for_level

__all__ = [
    "CompressionConfig",
    "get_compression_plan",
    "get_config_for_level"
]
