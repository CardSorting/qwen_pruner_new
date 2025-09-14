"""
Compression Step Configuration
==============================

Configuration for individual compression steps.
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class CompressionStep:
    """Configuration for a single compression step."""
    
    name: str
    technique: str
    config: Dict[str, Any]
    priority: int = 0
    required: bool = True
    quality_threshold: float = 0.95
    
    def __post_init__(self):
        """Validate step configuration after initialization."""
        if not self.name:
            raise ValueError("Step name cannot be empty")
        
        if not self.technique:
            raise ValueError("Technique cannot be empty")
        
        if not isinstance(self.config, dict):
            raise ValueError("Config must be a dictionary")
        
        if not 0.0 <= self.quality_threshold <= 1.0:
            raise ValueError("Quality threshold must be between 0.0 and 1.0")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert step to dictionary representation."""
        return {
            'name': self.name,
            'technique': self.technique,
            'config': self.config,
            'priority': self.priority,
            'required': self.required,
            'quality_threshold': self.quality_threshold
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CompressionStep':
        """Create step from dictionary representation."""
        return cls(
            name=data['name'],
            technique=data['technique'],
            config=data['config'],
            priority=data.get('priority', 0),
            required=data.get('required', True),
            quality_threshold=data.get('quality_threshold', 0.95)
        )
