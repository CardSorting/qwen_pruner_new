#!/usr/bin/env python3
"""
Quick Compression Analysis
=========================

Fast analysis of compression opportunities without loading full model tensors.
"""

import os
import json
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from safetensors import safe_open
from collections import defaultdict, Counter


@dataclass
class QuickCompressionAnalysis:
    """Quick compression analysis results."""
    file_size_mb: float
    total_tensors: int
    component_breakdown: Dict[str, int]
    dtype_breakdown: Dict[str, int]
    estimated_parameters: int
    compression_opportunities: Dict[str, Dict[str, Any]]
    recommendations: List[str]


def analyze_model_metadata(model_path: str) -> QuickCompressionAnalysis:
    """Analyze model metadata without loading full tensors."""
    print(f"🔍 Analyzing model metadata: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Get file size
    file_size_bytes = os.path.getsize(model_path)
    file_size_mb = file_size_bytes / (1024 * 1024)
    
    # Analyze tensor metadata
    component_counts = defaultdict(int)
    dtype_counts = Counter()
    total_estimated_params = 0
    
    print("📊 Reading tensor metadata...")
    
    with safe_open(model_path, framework='pt', device='cpu') as f:
        keys = list(f.keys())
        total_tensors = len(keys)
        
        for i, key in enumerate(keys):
            if i % 500 == 0:  # Progress indicator
                print(f"  Processed {i}/{total_tensors} tensors...")
            
            # Get tensor shape without loading data
            tensor_shape = f.get_slice(key).get_shape()
            tensor_dtype = f.get_slice(key).get_dtype()
            
            # Calculate parameters
            numel = 1
            for dim in tensor_shape:
                numel *= dim
            total_estimated_params += numel
            
            # Categorize by component
            component = get_component_type(key)
            component_counts[component] += numel
            
            # Count dtypes
            dtype_counts[tensor_dtype] += 1
    
    print(f"✅ Analysis complete: {total_estimated_params:,} parameters, {file_size_mb:.2f} MB")
    
    # Analyze compression opportunities
    compression_opportunities = analyze_compression_opportunities(
        file_size_mb, total_estimated_params, component_counts, dtype_counts
    )
    
    # Generate recommendations
    recommendations = generate_recommendations(compression_opportunities)
    
    return QuickCompressionAnalysis(
        file_size_mb=file_size_mb,
        total_tensors=total_tensors,
        component_breakdown=dict(component_counts),
        dtype_breakdown=dict(dtype_counts),
        estimated_parameters=total_estimated_params,
        compression_opportunities=compression_opportunities,
        recommendations=recommendations
    )


def get_component_type(key: str) -> str:
    """Determine component type from tensor key."""
    key_lower = key.lower()
    if 'conditioner' in key_lower or 'text_encoder' in key_lower:
        return 'conditioner'
    elif 'diffusion_model' in key_lower or 'transformer' in key_lower or 'unet' in key_lower:
        return 'diffusion_model'
    elif 'vae' in key_lower or 'first_stage_model' in key_lower:
        return 'vae'
    else:
        return 'other'


def analyze_compression_opportunities(file_size_mb: float, total_params: int, 
                                    component_counts: Dict[str, int], 
                                    dtype_counts: Dict[str, int]) -> Dict[str, Dict[str, Any]]:
    """Analyze compression opportunities based on metadata."""
    opportunities = {}
    
    # Current state analysis
    current_bytes_per_param = 4  # Assume float32
    current_size_bytes = total_params * current_bytes_per_param
    
    # Quantization opportunities
    quantization_levels = {
        'float16': {'bytes_per_param': 2, 'quality_impact': 0.02, 'feasibility': 0.95},
        'int8': {'bytes_per_param': 1, 'quality_impact': 0.05, 'feasibility': 0.85},
        'int4': {'bytes_per_param': 0.5, 'quality_impact': 0.10, 'feasibility': 0.60},
        'mixed_precision': {'bytes_per_param': 1.5, 'quality_impact': 0.03, 'feasibility': 0.90}
    }
    
    opportunities['quantization'] = {}
    for level, config in quantization_levels.items():
        new_size_bytes = total_params * config['bytes_per_param']
        size_reduction = (current_size_bytes - new_size_bytes) / current_size_bytes
        size_reduction_mb = (current_size_bytes - new_size_bytes) / (1024 * 1024)
        
        opportunities['quantization'][level] = {
            'size_reduction_percent': size_reduction * 100,
            'size_reduction_mb': size_reduction_mb,
            'new_size_mb': new_size_bytes / (1024 * 1024),
            'quality_impact': config['quality_impact'],
            'feasibility_score': config['feasibility']
        }
    
    # Compilation opportunities
    opportunities['compilation'] = {
        'torchscript': {
            'size_reduction_percent': 5,
            'inference_speedup': 1.2,
            'memory_reduction_percent': 10,
            'feasibility_score': 0.9,
            'quality_impact': 0.01
        },
        'onnx': {
            'size_reduction_percent': 8,
            'inference_speedup': 1.5,
            'memory_reduction_percent': 15,
            'feasibility_score': 0.7,
            'quality_impact': 0.02
        }
    }
    
    # Advanced compression opportunities
    opportunities['advanced'] = {
        'structured_pruning': {
            'size_reduction_percent': 15,  # Additional 15% beyond current pruning
            'quality_impact': 0.05,
            'feasibility_score': 0.8,
            'implementation_complexity': 'medium'
        },
        'huffman_coding': {
            'size_reduction_percent': 15,
            'quality_impact': 0.0,
            'feasibility_score': 0.9,
            'implementation_complexity': 'medium'
        },
        'low_rank_decomposition': {
            'size_reduction_percent': 25,
            'quality_impact': 0.08,
            'feasibility_score': 0.6,
            'implementation_complexity': 'high'
        }
    }
    
    return opportunities


def generate_recommendations(opportunities: Dict[str, Dict[str, Any]]) -> List[str]:
    """Generate compression recommendations."""
    recommendations = []
    
    # Collect all opportunities with their scores
    all_opportunities = []
    
    for category, methods in opportunities.items():
        for method, config in methods.items():
            score = config['feasibility_score'] * config['size_reduction_percent'] / 100
            all_opportunities.append((f"{category}_{method}", config, score))
    
    # Sort by combined score
    all_opportunities.sort(key=lambda x: x[2], reverse=True)
    
    # Generate recommendations
    for method_name, config, score in all_opportunities[:5]:
        if config['feasibility_score'] > 0.6:
            recommendations.append(method_name)
    
    return recommendations


def generate_compression_report(analysis: QuickCompressionAnalysis) -> str:
    """Generate compression analysis report."""
    report = []
    report.append("=" * 80)
    report.append("QUICK MODEL COMPRESSION ANALYSIS REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Current state
    report.append("📊 CURRENT MODEL STATE:")
    report.append(f"  File size: {analysis.file_size_mb:.2f} MB")
    report.append(f"  Total tensors: {analysis.total_tensors:,}")
    report.append(f"  Estimated parameters: {analysis.estimated_parameters:,}")
    report.append("")
    
    # Component breakdown
    report.append("🧩 COMPONENT BREAKDOWN:")
    for component, count in analysis.component_breakdown.items():
        percentage = (count / analysis.estimated_parameters) * 100
        report.append(f"  {component}: {count:,} parameters ({percentage:.1f}%)")
    report.append("")
    
    # Data type breakdown
    report.append("🔢 DATA TYPE BREAKDOWN:")
    for dtype, count in analysis.dtype_breakdown.items():
        report.append(f"  {dtype}: {count} tensors")
    report.append("")
    
    # Quantization opportunities
    report.append("🔢 QUANTIZATION OPPORTUNITIES:")
    for name, config in analysis.compression_opportunities['quantization'].items():
        report.append(f"  {name.upper()}:")
        report.append(f"    Size reduction: {config['size_reduction_percent']:.1f}% ({config['size_reduction_mb']:.2f} MB)")
        report.append(f"    Quality impact: {config['quality_impact']:.1%}")
        report.append(f"    Feasibility: {config['feasibility_score']:.1%}")
        report.append("")
    
    # Compilation opportunities
    report.append("⚡ COMPILATION OPPORTUNITIES:")
    for name, config in analysis.compression_opportunities['compilation'].items():
        report.append(f"  {name.upper()}:")
        report.append(f"    Size reduction: {config['size_reduction_percent']:.1f}%")
        report.append(f"    Inference speedup: {config['inference_speedup']:.1f}x")
        report.append(f"    Memory reduction: {config['memory_reduction_percent']:.1f}%")
        report.append(f"    Quality impact: {config['quality_impact']:.1%}")
        report.append("")
    
    # Advanced compression
    report.append("🚀 ADVANCED COMPRESSION OPPORTUNITIES:")
    for name, config in analysis.compression_opportunities['advanced'].items():
        report.append(f"  {name.replace('_', ' ').title()}:")
        report.append(f"    Size reduction: {config['size_reduction_percent']:.1f}%")
        report.append(f"    Quality impact: {config['quality_impact']:.1%}")
        report.append(f"    Feasibility: {config['feasibility_score']:.1%}")
        report.append(f"    Complexity: {config['implementation_complexity']}")
        report.append("")
    
    # Recommendations
    report.append("🎯 TOP RECOMMENDATIONS:")
    for i, rec in enumerate(analysis.recommendations, 1):
        report.append(f"  {i}. {rec.replace('_', ' ').title()}")
    report.append("")
    
    # Calculate potential total savings
    best_quantization = max(analysis.compression_opportunities['quantization'].values(), 
                           key=lambda x: x['size_reduction_percent'])
    best_compilation = max(analysis.compression_opportunities['compilation'].values(), 
                          key=lambda x: x['size_reduction_percent'])
    best_advanced = max(analysis.compression_opportunities['advanced'].values(), 
                       key=lambda x: x['size_reduction_percent'])
    
    total_potential_reduction = (
        best_quantization['size_reduction_percent'] +
        best_compilation['size_reduction_percent'] +
        best_advanced['size_reduction_percent']
    )
    total_potential_reduction = min(total_potential_reduction, 80)  # Cap at 80%
    
    potential_savings_mb = analysis.file_size_mb * (total_potential_reduction / 100)
    final_size_mb = analysis.file_size_mb - potential_savings_mb
    
    report.append("📈 COMPRESSION SUMMARY:")
    report.append(f"  Current size: {analysis.file_size_mb:.2f} MB")
    report.append(f"  Potential total reduction: {total_potential_reduction:.1f}%")
    report.append(f"  Potential savings: {potential_savings_mb:.2f} MB")
    report.append(f"  Final potential size: {final_size_mb:.2f} MB")
    report.append(f"  Compression ratio: {analysis.file_size_mb / final_size_mb:.2f}x")
    report.append("")
    
    report.append("=" * 80)
    
    return "\n".join(report)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Quick Model Compression Analysis")
    parser.add_argument("--model_path", required=True, help="Path to the model file")
    parser.add_argument("--output_dir", default="./compression_analysis", help="Output directory")
    parser.add_argument("--generate_report", action="store_true", help="Generate text report")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Run analysis
        analysis = analyze_model_metadata(args.model_path)
        
        # Save results
        results_path = os.path.join(args.output_dir, "quick_compression_analysis.json")
        with open(results_path, 'w') as f:
            json.dump({
                'file_size_mb': analysis.file_size_mb,
                'total_tensors': analysis.total_tensors,
                'component_breakdown': analysis.component_breakdown,
                'dtype_breakdown': analysis.dtype_breakdown,
                'estimated_parameters': analysis.estimated_parameters,
                'compression_opportunities': analysis.compression_opportunities,
                'recommendations': analysis.recommendations,
                'analysis_timestamp': time.time()
            }, f, indent=2)
        
        # Generate report
        if args.generate_report:
            report = generate_compression_report(analysis)
            report_path = os.path.join(args.output_dir, "quick_compression_report.txt")
            with open(report_path, 'w') as f:
                f.write(report)
            print(f"\n📄 Report saved to: {report_path}")
        
        # Print summary
        print(f"\n🎯 QUICK COMPRESSION ANALYSIS COMPLETE")
        print(f"📊 Current model size: {analysis.file_size_mb:.2f} MB")
        print(f"📈 Estimated parameters: {analysis.estimated_parameters:,}")
        print(f"💾 Results saved to: {results_path}")
        
        # Print top recommendations
        print(f"\n🎯 TOP RECOMMENDATIONS:")
        for i, rec in enumerate(analysis.recommendations[:3], 1):
            print(f"  {i}. {rec.replace('_', ' ').title()}")
        
        # Calculate potential savings
        best_quantization = max(analysis.compression_opportunities['quantization'].values(), 
                               key=lambda x: x['size_reduction_percent'])
        best_compilation = max(analysis.compression_opportunities['compilation'].values(), 
                              key=lambda x: x['size_reduction_percent'])
        best_advanced = max(analysis.compression_opportunities['advanced'].values(), 
                           key=lambda x: x['size_reduction_percent'])
        
        total_potential = min(
            best_quantization['size_reduction_percent'] +
            best_compilation['size_reduction_percent'] +
            best_advanced['size_reduction_percent'], 80
        )
        
        potential_savings = analysis.file_size_mb * (total_potential / 100)
        final_size = analysis.file_size_mb - potential_savings
        
        print(f"\n📈 POTENTIAL COMPRESSION:")
        print(f"  Total reduction: {total_potential:.1f}%")
        print(f"  Potential savings: {potential_savings:.2f} MB")
        print(f"  Final size: {final_size:.2f} MB")
        print(f"  Compression ratio: {analysis.file_size_mb / final_size:.2f}x")
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
