"""
Compression Step
===============

Defines individual compression steps in the compression pipeline.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass
class CompressionStep:
    """Represents a single compression step in the pipeline."""
    name: str
    technique: str
    config: Dict[str, Any]
    priority: int = 1
    required: bool = True
    quality_threshold: float = 0.9
    description: Optional[str] = None
    
    def __post_init__(self):
        """Post-initialization validation."""
        if not self.name:
            raise ValueError("Compression step name cannot be empty")
        if not self.technique:
            raise ValueError("Compression step technique cannot be empty")
        if self.priority < 1:
            raise ValueError("Compression step priority must be >= 1")
        if not 0 <= self.quality_threshold <= 1:
            raise ValueError("Quality threshold must be between 0 and 1")
    
    def __str__(self) -> str:
        """String representation of the compression step."""
        return f"CompressionStep(name='{self.name}', technique='{self.technique}', priority={self.priority})"
    
    def __repr__(self) -> str:
        """Detailed string representation."""
        return (f"CompressionStep(name='{self.name}', technique='{self.technique}', "
                f"config={self.config}, priority={self.priority}, required={self.required}, "
                f"quality_threshold={self.quality_threshold})")
