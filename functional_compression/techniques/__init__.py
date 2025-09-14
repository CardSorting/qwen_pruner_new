"""
Compression Techniques
======================

Individual compression techniques that can be applied to models while
preserving functionality.
"""

from .base import CompressionTechnique
from .quantization import QuantizationTechnique
from .pruning import PruningTechnique
from .low_rank import LowRankTechnique
from .knowledge_distillation import KnowledgeDistillationTechnique

__all__ = [
    "CompressionTechnique",
    "QuantizationTechnique", 
    "PruningTechnique",
    "LowRankTechnique",
    "KnowledgeDistillationTechnique"
]
