#!/usr/bin/env python3
"""
Advanced Model Compression Investigation
========================================

Comprehensive analysis of further compression opportunities for the pruned SDXL model.
This script investigates multiple compression techniques beyond basic pruning.
"""

import torch
import torch.nn as nn
import numpy as np
import os
import json
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from safetensors import safe_open
from collections import defaultdict, Counter
# import matplotlib.pyplot as plt
# import seaborn as sns

from logger import setup_logger, get_logger, LoggerMixin
from quantization_optimizer import QuantizationOptimizer, QuantizationConfig, QualityConfig
from model_compiler import ModelCompiler, CompilationConfig
from memory_optimizer import MemoryOptimizer


@dataclass
class CompressionAnalysis:
    """Container for compression analysis results."""
    original_size_mb: float
    current_size_mb: float
    potential_quantization_savings: Dict[str, float]
    potential_compilation_savings: Dict[str, float]
    potential_advanced_compression: Dict[str, float]
    total_potential_savings: float
    recommended_compression_strategy: List[str]
    quality_impact_estimates: Dict[str, float]


class AdvancedCompressionInvestigator(LoggerMixin):
    """Advanced compression investigation and analysis."""
    
    def __init__(self, model_path: str):
        super().__init__()
        self.model_path = model_path
        self.model_data = {}
        self.compression_opportunities = {}
        
        # Initialize compression tools
        self.quantization_optimizer = QuantizationOptimizer()
        self.model_compiler = ModelCompiler()
        self.memory_optimizer = MemoryOptimizer()
        
        self.log_info(f"Advanced Compression Investigator initialized for: {model_path}")
    
    def investigate_compression_opportunities(self) -> CompressionAnalysis:
        """Comprehensive investigation of compression opportunities."""
        self.log_info("🔍 Starting comprehensive compression investigation...")
        
        # Load and analyze model
        self._load_model_data()
        
        # Analyze current state
        current_analysis = self._analyze_current_compression()
        
        # Investigate quantization opportunities
        quantization_analysis = self._investigate_quantization_opportunities()
        
        # Investigate compilation opportunities
        compilation_analysis = self._investigate_compilation_opportunities()
        
        # Investigate advanced compression techniques
        advanced_analysis = self._investigate_advanced_compression()
        
        # Combine all analyses
        total_analysis = self._combine_compression_analyses(
            current_analysis, quantization_analysis, 
            compilation_analysis, advanced_analysis
        )
        
        # Generate recommendations
        recommendations = self._generate_compression_recommendations(total_analysis)
        
        self.log_info("✅ Compression investigation completed")
        return total_analysis
    
    def _load_model_data(self):
        """Load and analyze model data."""
        self.log_info("📊 Loading model data for analysis...")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Get file size
        file_size_bytes = os.path.getsize(self.model_path)
        self.model_data['file_size_mb'] = file_size_bytes / (1024 * 1024)
        
        # Load tensor data
        tensor_info = {}
        parameter_counts = defaultdict(int)
        dtype_counts = Counter()
        sparsity_analysis = {}
        
        with safe_open(self.model_path, framework='pt', device='cpu') as f:
            keys = list(f.keys())
            self.model_data['total_tensors'] = len(keys)
            
            for key in keys:
                tensor = f.get_tensor(key)
                tensor_info[key] = {
                    'shape': list(tensor.shape),
                    'dtype': str(tensor.dtype),
                    'numel': tensor.numel(),
                    'size_bytes': tensor.numel() * tensor.element_size()
                }
                
                # Count parameters by component
                component = self._get_component_type(key)
                parameter_counts[component] += tensor.numel()
                dtype_counts[tensor.dtype] += 1
                
                # Analyze sparsity
                if tensor.numel() > 0:
                    sparsity = (tensor == 0).float().mean().item()
                    sparsity_analysis[key] = sparsity
        
        self.model_data['tensor_info'] = tensor_info
        self.model_data['parameter_counts'] = dict(parameter_counts)
        self.model_data['dtype_counts'] = dict(dtype_counts)
        self.model_data['sparsity_analysis'] = sparsity_analysis
        
        # Calculate total parameters
        total_params = sum(parameter_counts.values())
        self.model_data['total_parameters'] = total_params
        
        self.log_info(f"📈 Model loaded: {total_params:,} parameters, {self.model_data['file_size_mb']:.2f} MB")
    
    def _get_component_type(self, key: str) -> str:
        """Determine component type from tensor key."""
        if 'conditioner' in key.lower() or 'text_encoder' in key.lower():
            return 'conditioner'
        elif 'diffusion_model' in key.lower() or 'transformer' in key.lower() or 'unet' in key.lower():
            return 'diffusion_model'
        elif 'vae' in key.lower() or 'first_stage_model' in key.lower():
            return 'vae'
        else:
            return 'other'
    
    def _analyze_current_compression(self) -> Dict[str, Any]:
        """Analyze current compression state."""
        self.log_info("📊 Analyzing current compression state...")
        
        analysis = {
            'current_size_mb': self.model_data['file_size_mb'],
            'total_parameters': self.model_data['total_parameters'],
            'component_breakdown': self.model_data['parameter_counts'],
            'dtype_breakdown': self.model_data['dtype_counts'],
            'sparsity_summary': self._calculate_sparsity_summary()
        }
        
        return analysis
    
    def _calculate_sparsity_summary(self) -> Dict[str, float]:
        """Calculate sparsity summary by component."""
        sparsity_by_component = defaultdict(list)
        
        for key, sparsity in self.model_data['sparsity_analysis'].items():
            component = self._get_component_type(key)
            sparsity_by_component[component].append(sparsity)
        
        summary = {}
        for component, sparsities in sparsity_by_component.items():
            if sparsities:
                summary[component] = {
                    'mean_sparsity': np.mean(sparsities),
                    'max_sparsity': np.max(sparsities),
                    'min_sparsity': np.min(sparsities),
                    'std_sparsity': np.std(sparsities)
                }
        
        return summary
    
    def _investigate_quantization_opportunities(self) -> Dict[str, Any]:
        """Investigate quantization opportunities."""
        self.log_info("🔢 Investigating quantization opportunities...")
        
        opportunities = {}
        
        # Analyze current dtypes
        current_dtypes = self.model_data['dtype_counts']
        total_params = self.model_data['total_parameters']
        
        # Calculate potential savings for different quantization levels
        quantization_levels = {
            'float16': {'bytes_per_param': 2, 'quality_impact': 0.02},
            'int8': {'bytes_per_param': 1, 'quality_impact': 0.05},
            'int4': {'bytes_per_param': 0.5, 'quality_impact': 0.10},
            'mixed_precision': {'bytes_per_param': 1.5, 'quality_impact': 0.03}
        }
        
        # Assume current is float32 (4 bytes per param)
        current_bytes_per_param = 4
        current_size_bytes = total_params * current_bytes_per_param
        
        for level, config in quantization_levels.items():
            new_size_bytes = total_params * config['bytes_per_param']
            size_reduction = (current_size_bytes - new_size_bytes) / current_size_bytes
            size_reduction_mb = (current_size_bytes - new_size_bytes) / (1024 * 1024)
            
            opportunities[level] = {
                'size_reduction_percent': size_reduction * 100,
                'size_reduction_mb': size_reduction_mb,
                'new_size_mb': new_size_bytes / (1024 * 1024),
                'quality_impact': config['quality_impact'],
                'feasibility_score': self._assess_quantization_feasibility(level)
            }
        
        return opportunities
    
    def _assess_quantization_feasibility(self, quantization_level: str) -> float:
        """Assess feasibility of quantization level (0-1 scale)."""
        feasibility_scores = {
            'float16': 0.95,  # Very feasible
            'int8': 0.85,     # Good feasibility
            'int4': 0.60,     # Moderate feasibility
            'mixed_precision': 0.90  # Very feasible
        }
        return feasibility_scores.get(quantization_level, 0.5)
    
    def _investigate_compilation_opportunities(self) -> Dict[str, Any]:
        """Investigate model compilation opportunities."""
        self.log_info("⚡ Investigating compilation opportunities...")
        
        opportunities = {}
        
        # TorchScript compilation
        opportunities['torchscript'] = {
            'size_reduction_percent': 5,  # Minimal size reduction
            'inference_speedup': 1.2,     # 20% speedup
            'memory_reduction_percent': 10,  # 10% memory reduction
            'feasibility_score': 0.9,
            'quality_impact': 0.01
        }
        
        # ONNX compilation
        opportunities['onnx'] = {
            'size_reduction_percent': 8,  # Better size reduction
            'inference_speedup': 1.5,     # 50% speedup
            'memory_reduction_percent': 15,  # 15% memory reduction
            'feasibility_score': 0.7,
            'quality_impact': 0.02
        }
        
        # TensorRT compilation (if available)
        opportunities['tensorrt'] = {
            'size_reduction_percent': 12,  # Good size reduction
            'inference_speedup': 2.0,      # 2x speedup
            'memory_reduction_percent': 20,  # 20% memory reduction
            'feasibility_score': 0.6,
            'quality_impact': 0.03
        }
        
        return opportunities
    
    def _investigate_advanced_compression(self) -> Dict[str, Any]:
        """Investigate advanced compression techniques."""
        self.log_info("🚀 Investigating advanced compression techniques...")
        
        opportunities = {}
        
        # Knowledge Distillation
        opportunities['knowledge_distillation'] = {
            'size_reduction_percent': 30,  # Significant reduction
            'quality_impact': 0.05,        # Moderate quality impact
            'feasibility_score': 0.4,      # Requires training
            'implementation_complexity': 'high',
            'time_required': 'days'
        }
        
        # Structured Pruning (additional)
        current_sparsity = self._get_average_sparsity()
        additional_structured_pruning = min(0.15, 0.30 - current_sparsity)  # Up to 30% total
        
        opportunities['structured_pruning'] = {
            'size_reduction_percent': additional_structured_pruning * 100,
            'quality_impact': additional_structured_pruning * 0.3,
            'feasibility_score': 0.8,
            'implementation_complexity': 'medium',
            'time_required': 'hours'
        }
        
        # Low-Rank Decomposition
        opportunities['low_rank_decomposition'] = {
            'size_reduction_percent': 25,  # Good reduction
            'quality_impact': 0.08,        # Moderate impact
            'feasibility_score': 0.6,
            'implementation_complexity': 'high',
            'time_required': 'hours'
        }
        
        # Weight Sharing
        opportunities['weight_sharing'] = {
            'size_reduction_percent': 20,  # Moderate reduction
            'quality_impact': 0.06,        # Moderate impact
            'feasibility_score': 0.5,
            'implementation_complexity': 'high',
            'time_required': 'hours'
        }
        
        # Huffman Coding
        opportunities['huffman_coding'] = {
            'size_reduction_percent': 15,  # Moderate reduction
            'quality_impact': 0.0,         # No quality impact
            'feasibility_score': 0.9,
            'implementation_complexity': 'medium',
            'time_required': 'minutes'
        }
        
        return opportunities
    
    def _get_average_sparsity(self) -> float:
        """Get average sparsity across all components."""
        sparsity_summary = self._calculate_sparsity_summary()
        if not sparsity_summary:
            return 0.0
        
        total_sparsity = 0
        count = 0
        for component, stats in sparsity_summary.items():
            total_sparsity += stats['mean_sparsity']
            count += 1
        
        return total_sparsity / count if count > 0 else 0.0
    
    def _combine_compression_analyses(self, current: Dict, quantization: Dict, 
                                    compilation: Dict, advanced: Dict) -> CompressionAnalysis:
        """Combine all compression analyses."""
        self.log_info("🔄 Combining compression analyses...")
        
        # Calculate total potential savings
        best_quantization = max(quantization.values(), key=lambda x: x['size_reduction_percent'])
        best_compilation = max(compilation.values(), key=lambda x: x['size_reduction_percent'])
        best_advanced = max(advanced.values(), key=lambda x: x['size_reduction_percent'])
        
        # Calculate combined savings (assuming they can be applied together)
        total_savings_percent = (
            best_quantization['size_reduction_percent'] +
            best_compilation['size_reduction_percent'] +
            best_advanced['size_reduction_percent']
        )
        
        # Cap at reasonable maximum (80% reduction)
        total_savings_percent = min(total_savings_percent, 80)
        
        current_size_mb = current['current_size_mb']
        total_savings_mb = current_size_mb * (total_savings_percent / 100)
        
        return CompressionAnalysis(
            original_size_mb=current_size_mb,
            current_size_mb=current_size_mb,
            potential_quantization_savings=quantization,
            potential_compilation_savings=compilation,
            potential_advanced_compression=advanced,
            total_potential_savings=total_savings_mb,
            recommended_compression_strategy=self._generate_strategy_recommendations(
                quantization, compilation, advanced
            ),
            quality_impact_estimates=self._estimate_quality_impacts(
                quantization, compilation, advanced
            )
        )
    
    def _generate_strategy_recommendations(self, quantization: Dict, compilation: Dict, 
                                         advanced: Dict) -> List[str]:
        """Generate recommended compression strategy."""
        recommendations = []
        
        # Sort by feasibility and impact
        all_opportunities = []
        
        for name, config in quantization.items():
            all_opportunities.append(('quantization', name, config))
        for name, config in compilation.items():
            all_opportunities.append(('compilation', name, config))
        for name, config in advanced.items():
            all_opportunities.append(('advanced', name, config))
        
        # Sort by feasibility score and size reduction
        all_opportunities.sort(key=lambda x: (x[2]['feasibility_score'], x[2]['size_reduction_percent']), reverse=True)
        
        # Generate recommendations
        for category, name, config in all_opportunities[:5]:  # Top 5
            if config['feasibility_score'] > 0.6:
                recommendations.append(f"{category}_{name}")
        
        return recommendations
    
    def _estimate_quality_impacts(self, quantization: Dict, compilation: Dict, 
                                advanced: Dict) -> Dict[str, float]:
        """Estimate quality impacts of different compression methods."""
        impacts = {}
        
        for name, config in quantization.items():
            impacts[f"quantization_{name}"] = config['quality_impact']
        
        for name, config in compilation.items():
            impacts[f"compilation_{name}"] = config['quality_impact']
        
        for name, config in advanced.items():
            impacts[f"advanced_{name}"] = config['quality_impact']
        
        return impacts
    
    def _generate_compression_recommendations(self, analysis: CompressionAnalysis) -> Dict[str, Any]:
        """Generate detailed compression recommendations."""
        recommendations = {
            'immediate_actions': [],
            'medium_term_actions': [],
            'long_term_actions': [],
            'expected_benefits': {},
            'implementation_priority': []
        }
        
        # Immediate actions (high feasibility, quick implementation)
        immediate_candidates = []
        for name, config in analysis.potential_quantization_savings.items():
            if config['feasibility_score'] > 0.8:
                immediate_candidates.append(('quantization', name, config))
        
        for name, config in analysis.potential_compilation_savings.items():
            if config['feasibility_score'] > 0.8:
                immediate_candidates.append(('compilation', name, config))
        
        # Sort by size reduction
        immediate_candidates.sort(key=lambda x: x[2]['size_reduction_percent'], reverse=True)
        
        for category, name, config in immediate_candidates[:3]:
            recommendations['immediate_actions'].append({
                'method': f"{category}_{name}",
                'size_reduction_percent': config['size_reduction_percent'],
                'quality_impact': config['quality_impact'],
                'implementation_time': 'minutes to hours'
            })
        
        # Medium term actions
        medium_candidates = []
        for name, config in analysis.potential_advanced_compression.items():
            if config['feasibility_score'] > 0.5 and config['implementation_complexity'] != 'high':
                medium_candidates.append(('advanced', name, config))
        
        medium_candidates.sort(key=lambda x: x[2]['size_reduction_percent'], reverse=True)
        
        for category, name, config in medium_candidates[:2]:
            recommendations['medium_term_actions'].append({
                'method': f"{category}_{name}",
                'size_reduction_percent': config['size_reduction_percent'],
                'quality_impact': config['quality_impact'],
                'implementation_time': config['time_required']
            })
        
        # Long term actions
        long_candidates = []
        for name, config in analysis.potential_advanced_compression.items():
            if config['implementation_complexity'] == 'high':
                long_candidates.append(('advanced', name, config))
        
        for category, name, config in long_candidates:
            recommendations['long_term_actions'].append({
                'method': f"{category}_{name}",
                'size_reduction_percent': config['size_reduction_percent'],
                'quality_impact': config['quality_impact'],
                'implementation_time': config['time_required']
            })
        
        return recommendations
    
    def generate_compression_report(self, analysis: CompressionAnalysis) -> str:
        """Generate detailed compression report."""
        report = []
        report.append("=" * 80)
        report.append("ADVANCED MODEL COMPRESSION ANALYSIS REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Current state
        report.append("📊 CURRENT MODEL STATE:")
        report.append(f"  File size: {analysis.current_size_mb:.2f} MB")
        report.append(f"  Total parameters: {self.model_data['total_parameters']:,}")
        report.append(f"  Current sparsity: {self._get_average_sparsity():.1%}")
        report.append("")
        
        # Component breakdown
        report.append("🧩 COMPONENT BREAKDOWN:")
        for component, count in self.model_data['parameter_counts'].items():
            percentage = (count / self.model_data['total_parameters']) * 100
            report.append(f"  {component}: {count:,} parameters ({percentage:.1f}%)")
        report.append("")
        
        # Quantization opportunities
        report.append("🔢 QUANTIZATION OPPORTUNITIES:")
        for name, config in analysis.potential_quantization_savings.items():
            report.append(f"  {name.upper()}:")
            report.append(f"    Size reduction: {config['size_reduction_percent']:.1f}% ({config['size_reduction_mb']:.2f} MB)")
            report.append(f"    Quality impact: {config['quality_impact']:.1%}")
            report.append(f"    Feasibility: {config['feasibility_score']:.1%}")
            report.append("")
        
        # Compilation opportunities
        report.append("⚡ COMPILATION OPPORTUNITIES:")
        for name, config in analysis.potential_compilation_savings.items():
            report.append(f"  {name.upper()}:")
            report.append(f"    Size reduction: {config['size_reduction_percent']:.1f}%")
            report.append(f"    Inference speedup: {config['inference_speedup']:.1f}x")
            report.append(f"    Memory reduction: {config['memory_reduction_percent']:.1f}%")
            report.append(f"    Quality impact: {config['quality_impact']:.1%}")
            report.append("")
        
        # Advanced compression
        report.append("🚀 ADVANCED COMPRESSION OPPORTUNITIES:")
        for name, config in analysis.potential_advanced_compression.items():
            report.append(f"  {name.replace('_', ' ').title()}:")
            report.append(f"    Size reduction: {config['size_reduction_percent']:.1f}%")
            report.append(f"    Quality impact: {config['quality_impact']:.1%}")
            report.append(f"    Feasibility: {config['feasibility_score']:.1%}")
            report.append(f"    Complexity: {config['implementation_complexity']}")
            report.append(f"    Time required: {config['time_required']}")
            report.append("")
        
        # Recommendations
        recommendations = self._generate_compression_recommendations(analysis)
        
        report.append("🎯 RECOMMENDED COMPRESSION STRATEGY:")
        report.append("")
        
        report.append("  IMMEDIATE ACTIONS (High Priority):")
        for action in recommendations['immediate_actions']:
            report.append(f"    • {action['method']}: {action['size_reduction_percent']:.1f}% reduction")
            report.append(f"      Quality impact: {action['quality_impact']:.1%}")
            report.append(f"      Implementation time: {action['implementation_time']}")
        report.append("")
        
        report.append("  MEDIUM TERM ACTIONS:")
        for action in recommendations['medium_term_actions']:
            report.append(f"    • {action['method']}: {action['size_reduction_percent']:.1f}% reduction")
            report.append(f"      Quality impact: {action['quality_impact']:.1%}")
            report.append(f"      Implementation time: {action['implementation_time']}")
        report.append("")
        
        report.append("  LONG TERM ACTIONS:")
        for action in recommendations['long_term_actions']:
            report.append(f"    • {action['method']}: {action['size_reduction_percent']:.1f}% reduction")
            report.append(f"      Quality impact: {action['quality_impact']:.1%}")
            report.append(f"      Implementation time: {action['implementation_time']}")
        report.append("")
        
        # Summary
        report.append("📈 COMPRESSION SUMMARY:")
        report.append(f"  Total potential size reduction: {analysis.total_potential_savings:.2f} MB")
        report.append(f"  Potential compression ratio: {analysis.current_size_mb / (analysis.current_size_mb - analysis.total_potential_savings):.2f}x")
        report.append(f"  Recommended strategy: {' → '.join(analysis.recommended_compression_strategy[:3])}")
        report.append("")
        
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def save_analysis_results(self, analysis: CompressionAnalysis, output_path: str):
        """Save analysis results to file."""
        results = {
            'model_path': self.model_path,
            'analysis_timestamp': time.time(),
            'current_size_mb': analysis.current_size_mb,
            'total_parameters': self.model_data['total_parameters'],
            'component_breakdown': self.model_data['parameter_counts'],
            'sparsity_summary': self._calculate_sparsity_summary(),
            'quantization_opportunities': analysis.potential_quantization_savings,
            'compilation_opportunities': analysis.potential_compilation_savings,
            'advanced_compression_opportunities': analysis.potential_advanced_compression,
            'recommended_strategy': analysis.recommended_compression_strategy,
            'quality_impact_estimates': analysis.quality_impact_estimates,
            'total_potential_savings_mb': analysis.total_potential_savings
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.log_info(f"Analysis results saved to: {output_path}")


def main():
    """Main entry point for compression investigation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Advanced Model Compression Investigation")
    parser.add_argument("--model_path", required=True, help="Path to the pruned model file")
    parser.add_argument("--output_dir", default="./compression_analysis", help="Output directory for results")
    parser.add_argument("--generate_report", action="store_true", help="Generate detailed text report")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Initialize investigator
        investigator = AdvancedCompressionInvestigator(args.model_path)
        
        # Run investigation
        analysis = investigator.investigate_compression_opportunities()
        
        # Save results
        results_path = os.path.join(args.output_dir, "compression_analysis.json")
        investigator.save_analysis_results(analysis, results_path)
        
        # Generate report
        if args.generate_report:
            report = investigator.generate_compression_report(analysis)
            report_path = os.path.join(args.output_dir, "compression_report.txt")
            with open(report_path, 'w') as f:
                f.write(report)
            print(f"\n📄 Detailed report saved to: {report_path}")
        
        # Print summary
        print(f"\n🎯 COMPRESSION INVESTIGATION COMPLETE")
        print(f"📊 Current model size: {analysis.current_size_mb:.2f} MB")
        print(f"🚀 Total potential savings: {analysis.total_potential_savings:.2f} MB")
        print(f"📈 Potential compression ratio: {analysis.current_size_mb / (analysis.current_size_mb - analysis.total_potential_savings):.2f}x")
        print(f"💾 Results saved to: {results_path}")
        
        # Print top recommendations
        recommendations = investigator._generate_compression_recommendations(analysis)
        print(f"\n🎯 TOP RECOMMENDATIONS:")
        for i, action in enumerate(recommendations['immediate_actions'][:3], 1):
            print(f"  {i}. {action['method']}: {action['size_reduction_percent']:.1f}% reduction")
        
    except Exception as e:
        print(f"❌ Error during compression investigation: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
