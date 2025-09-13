#!/usr/bin/env python3
"""
Comprehensive prompting benchmark suite for testing pruned models.
Provides various test prompts to evaluate model performance across different scenarios.
"""

from typing import List, Dict, Any, Tuple
from dataclasses import dataclass


@dataclass
class BenchmarkPrompt:
    """Represents a benchmark prompt with metadata."""
    prompt: str
    negative_prompt: str = ""
    category: str = "general"
    difficulty: str = "medium"  # easy, medium, hard
    description: str = ""
    expected_features: List[str] = None
    test_params: Dict[str, Any] = None


class PromptingBenchmark:
    """Comprehensive prompting benchmark suite."""
    
    def __init__(self):
        self.prompts = self._initialize_benchmark_prompts()
    
    def _initialize_benchmark_prompts(self) -> List[BenchmarkPrompt]:
        """Initialize the complete set of benchmark prompts."""
        prompts = []
        
        # Basic Generation Tests
        prompts.extend(self._get_basic_prompts())
        
        # Composition Tests
        prompts.extend(self._get_composition_prompts())
        
        # Style Tests
        prompts.extend(self._get_style_prompts())
        
        # Technical Tests
        prompts.extend(self._get_technical_prompts())
        
        # Edge Cases
        prompts.extend(self._get_edge_case_prompts())
        
        return prompts
    
    def _get_basic_prompts(self) -> List[BenchmarkPrompt]:
        """Basic generation prompts to test fundamental capabilities."""
        return [
            BenchmarkPrompt(
                prompt="A beautiful sunset over mountains",
                category="basic",
                difficulty="easy",
                description="Simple landscape generation",
                expected_features=["mountains", "sunset", "sky"]
            ),
            BenchmarkPrompt(
                prompt="A cute cat sitting on a windowsill",
                category="basic",
                difficulty="easy",
                description="Simple object generation",
                expected_features=["cat", "window", "indoor scene"]
            ),
            BenchmarkPrompt(
                prompt="A portrait of a young woman with long hair",
                category="basic",
                difficulty="medium",
                description="Portrait generation",
                expected_features=["face", "hair", "portrait"]
            ),
            BenchmarkPrompt(
                prompt="A vintage car parked on a city street",
                category="basic",
                difficulty="medium",
                description="Vehicle and urban environment",
                expected_features=["car", "street", "urban"]
            )
        ]
    
    def _get_composition_prompts(self) -> List[BenchmarkPrompt]:
        """Complex composition prompts to test multi-object generation."""
        return [
            BenchmarkPrompt(
                prompt="A group of friends having a picnic in a park with trees and flowers",
                category="composition",
                difficulty="medium",
                description="Multiple people and objects in a scene",
                expected_features=["people", "picnic", "park", "trees", "flowers"],
                negative_prompt="blurry, distorted, missing limbs"
            ),
            BenchmarkPrompt(
                prompt="A busy marketplace with vendors selling fruits, vegetables, and crafts",
                category="composition",
                difficulty="hard",
                description="Complex scene with many objects",
                expected_features=["market", "vendors", "fruits", "vegetables", "crowd"],
                negative_prompt="empty, few people, sparse"
            ),
            BenchmarkPrompt(
                prompt="A cozy living room with a fireplace, bookshelf, and comfortable chair",
                category="composition",
                difficulty="medium",
                description="Interior design with multiple furniture pieces",
                expected_features=["fireplace", "bookshelf", "chair", "living room"],
                negative_prompt="cluttered, messy, cramped"
            )
        ]
    
    def _get_style_prompts(self) -> List[BenchmarkPrompt]:
        """Style-specific prompts to test artistic capabilities."""
        return [
            BenchmarkPrompt(
                prompt="A painting in the style of Van Gogh, showing a starry night over a village",
                category="style",
                difficulty="hard",
                description="Artistic style reproduction",
                expected_features=["starry sky", "village", "painterly style"],
                negative_prompt="photorealistic, clean lines, modern"
            ),
            BenchmarkPrompt(
                prompt="A cyberpunk cityscape at night with neon lights and flying cars",
                category="style",
                difficulty="hard",
                description="Futuristic sci-fi style",
                expected_features=["neon lights", "flying cars", "cyberpunk", "night"],
                negative_prompt="medieval, historical, daylight"
            ),
            BenchmarkPrompt(
                prompt="A watercolor painting of a garden with blooming roses",
                category="style",
                difficulty="medium",
                description="Watercolor artistic style",
                expected_features=["roses", "garden", "watercolor effect"],
                negative_prompt="oil painting, digital art, sharp edges"
            ),
            BenchmarkPrompt(
                prompt="A minimalist black and white photograph of a tree silhouette",
                category="style",
                difficulty="medium",
                description="Minimalist photography style",
                expected_features=["tree", "silhouette", "black and white"],
                negative_prompt="colorful, busy, complex background"
            )
        ]
    
    def _get_technical_prompts(self) -> List[BenchmarkPrompt]:
        """Technical prompts to test specific capabilities."""
        return [
            BenchmarkPrompt(
                prompt="A detailed architectural drawing of a modern house with clean lines",
                category="technical",
                difficulty="hard",
                description="Technical drawing precision",
                expected_features=["architecture", "clean lines", "detailed"],
                negative_prompt="sketchy, rough, artistic"
            ),
            BenchmarkPrompt(
                prompt="A macro photograph of a bee on a flower with incredible detail",
                category="technical",
                difficulty="hard",
                description="Macro photography detail",
                expected_features=["bee", "flower", "macro detail"],
                negative_prompt="blurry, low detail, distant"
            ),
            BenchmarkPrompt(
                prompt="A medical illustration showing the human heart anatomy",
                category="technical",
                difficulty="hard",
                description="Medical/scientific illustration",
                expected_features=["heart", "anatomy", "medical accuracy"],
                negative_prompt="artistic, stylized, cartoon"
            )
        ]
    
    def _get_edge_case_prompts(self) -> List[BenchmarkPrompt]:
        """Edge case prompts to test model robustness."""
        return [
            BenchmarkPrompt(
                prompt="A surreal dreamscape with floating islands and upside-down trees",
                category="edge_case",
                difficulty="hard",
                description="Surreal/impossible scenarios",
                expected_features=["floating islands", "upside-down trees", "surreal"],
                negative_prompt="realistic, normal physics"
            ),
            BenchmarkPrompt(
                prompt="A transparent glass sculpture of a horse standing in a gallery",
                category="edge_case",
                difficulty="hard",
                description="Transparency and material properties",
                expected_features=["glass", "transparent", "horse", "sculpture"],
                negative_prompt="opaque, solid color"
            ),
            BenchmarkPrompt(
                prompt="A scene with multiple light sources creating complex shadows",
                category="edge_case",
                difficulty="hard",
                description="Complex lighting scenarios",
                expected_features=["multiple lights", "complex shadows"],
                negative_prompt="uniform lighting, simple shadows"
            )
        ]
    
    def get_prompts_by_category(self, category: str) -> List[BenchmarkPrompt]:
        """Get prompts filtered by category."""
        return [p for p in self.prompts if p.category == category]
    
    def get_prompts_by_difficulty(self, difficulty: str) -> List[BenchmarkPrompt]:
        """Get prompts filtered by difficulty."""
        return [p for p in self.prompts if p.difficulty == difficulty]
    
    def get_benchmark_suite(self, categories: List[str] = None, difficulties: List[str] = None,
                           max_prompts: int = None) -> List[BenchmarkPrompt]:
        """
        Get a filtered benchmark suite.
        
        Args:
            categories: List of categories to include (None for all)
            difficulties: List of difficulties to include (None for all)
            max_prompts: Maximum number of prompts to return (None for all)
            
        Returns:
            Filtered list of benchmark prompts
        """
        filtered_prompts = self.prompts
        
        if categories:
            filtered_prompts = [p for p in filtered_prompts if p.category in categories]
        
        if difficulties:
            filtered_prompts = [p for p in filtered_prompts if p.difficulty in difficulties]
        
        if max_prompts and len(filtered_prompts) > max_prompts:
            filtered_prompts = filtered_prompts[:max_prompts]
        
        return filtered_prompts
    
    def get_quick_benchmark(self) -> List[BenchmarkPrompt]:
        """Get a quick benchmark suite with 5 representative prompts."""
        return [
            self.prompts[0],  # Basic sunset
            self.prompts[4],  # Composition - picnic
            self.prompts[7],  # Style - Van Gogh
            self.prompts[10], # Technical - architecture
            self.prompts[13]  # Edge case - surreal
        ]
    
    def get_comprehensive_benchmark(self) -> List[BenchmarkPrompt]:
        """Get the full benchmark suite."""
        return self.prompts
    
    def get_category_summary(self) -> Dict[str, int]:
        """Get a summary of prompts by category."""
        summary = {}
        for prompt in self.prompts:
            category = prompt.category
            summary[category] = summary.get(category, 0) + 1
        return summary
    
    def get_difficulty_summary(self) -> Dict[str, int]:
        """Get a summary of prompts by difficulty."""
        summary = {}
        for prompt in self.prompts:
            difficulty = prompt.difficulty
            summary[difficulty] = summary.get(difficulty, 0) + 1
        return summary
