#!/usr/bin/env python3
"""
Markdown report generation for test results and findings.
Creates comprehensive reports with test results, images, and analysis.
"""

import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from PIL import Image
import base64
from io import BytesIO


class MarkdownReportGenerator:
    """Generates comprehensive markdown reports from test results."""
    
    def __init__(self):
        self.report_sections = []
        self.images = []
        self.metadata = {}
    
    def generate_comprehensive_report(self, test_results: Dict[str, Any], 
                                    output_dir: str, model_path: str) -> str:
        """
        Generate a comprehensive markdown report from test results.
        
        Args:
            test_results: Complete test results dictionary
            output_dir: Directory to save the report
            model_path: Path to the tested model
            
        Returns:
            Path to the generated markdown file
        """
        self._reset()
        self._collect_metadata(test_results, model_path)
        
        # Generate report sections
        self._add_header()
        self._add_executive_summary(test_results)
        self._add_model_information(test_results)
        self._add_test_results(test_results)
        self._add_benchmark_results(test_results)
        self._add_performance_metrics(test_results)
        self._add_quality_assessment(test_results)
        self._add_generated_images(test_results, output_dir)
        self._add_recommendations(test_results)
        self._add_technical_details(test_results)
        self._add_footer()
        
        # Save report
        report_content = "\n\n".join(self.report_sections)
        report_path = os.path.join(output_dir, "test_report.md")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        return report_path
    
    def _reset(self):
        """Reset the report generator state."""
        self.report_sections = []
        self.images = []
        self.metadata = {}
    
    def _collect_metadata(self, test_results: Dict[str, Any], model_path: str):
        """Collect metadata from test results."""
        self.metadata = {
            'model_path': model_path,
            'model_name': os.path.basename(model_path),
            'test_timestamp': test_results.get('timestamp', datetime.now().isoformat()),
            'test_duration': test_results.get('total_duration', 0),
            'success': test_results.get('success', False),
            'device': test_results.get('device', 'unknown'),
            'model_type': test_results.get('model_type', 'unknown')
        }
    
    def _add_header(self):
        """Add report header."""
        header = f"""# Model Testing Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Model:** {self.metadata['model_name']}  
**Status:** {'✅ PASSED' if self.metadata['success'] else '❌ FAILED'}  

---
"""
        self.report_sections.append(header)
    
    def _add_executive_summary(self, test_results: Dict[str, Any]):
        """Add executive summary section."""
        test_steps = test_results.get('test_steps', [])
        successful_steps = sum(1 for step in test_steps if step.get('success', False))
        total_steps = len(test_steps)
        
        summary = f"""## Executive Summary

This report presents the results of comprehensive testing performed on the model **{self.metadata['model_name']}**.

### Key Findings
- **Overall Status:** {'✅ PASSED' if self.metadata['success'] else '❌ FAILED'}
- **Test Duration:** {self.metadata['test_duration']:.2f} seconds
- **Success Rate:** {successful_steps}/{total_steps} test steps passed ({successful_steps/total_steps*100:.1f}%)
- **Device:** {self.metadata['device']}
- **Model Type:** {self.metadata['model_type']}

### Test Overview
The model underwent {total_steps} comprehensive test steps including:
- Model detection and validation
- Memory analysis and requirements
- Pipeline loading and compatibility
- Image generation capabilities
- Performance benchmarking
- Quality assessment

"""
        
        if not self.metadata['success']:
            error = test_results.get('error', 'Unknown error')
            summary += f"### Issues Identified\n- **Error:** {error}\n\n"
        
        self.report_sections.append(summary)
    
    def _add_model_information(self, test_results: Dict[str, Any]):
        """Add model information section."""
        model_info = """## Model Information

| Property | Value |
|----------|-------|
| **Model Path** | `{}` |
| **Model Type** | {} |
| **File Format** | {} |
| **File Size** | {} MB |
| **Device** | {} |

""".format(
            self.metadata['model_path'],
            self.metadata['model_type'],
            test_results.get('format', 'Unknown'),
            test_results.get('file_size_mb', 'Unknown'),
            self.metadata['device']
        )
        
        # Add memory requirements if available
        memory_analysis = next((step for step in test_results.get('test_steps', []) 
                               if step.get('name') == 'Memory Analysis'), None)
        if memory_analysis and memory_analysis.get('data'):
            memory_data = memory_analysis['data']
            model_info += f"""### Memory Requirements

| Metric | Value |
|--------|-------|
| **Estimated RAM** | {memory_data.get('estimated_ram_mb', 'Unknown')} MB |
| **Estimated VRAM** | {memory_data.get('estimated_vram_mb', 'Unknown')} MB |
| **Recommendations** | {', '.join(memory_data.get('recommendations', ['None']))} |

"""
        
        self.report_sections.append(model_info)
    
    def _add_test_results(self, test_results: Dict[str, Any]):
        """Add detailed test results section."""
        test_steps = test_results.get('test_steps', [])
        
        results = """## Test Results

| Test Step | Status | Duration | Details |
|-----------|--------|----------|---------|
"""
        
        for step in test_steps:
            status = "✅ PASSED" if step.get('success', False) else "❌ FAILED"
            duration = f"{step.get('duration', 0):.2f}s"
            details = step.get('error', 'Success') if not step.get('success', False) else 'Completed successfully'
            
            results += f"| **{step.get('name', 'Unknown')}** | {status} | {duration} | {details} |\n"
        
        results += "\n"
        
        # Add detailed results for failed tests
        failed_tests = [step for step in test_steps if not step.get('success', False)]
        if failed_tests:
            results += "### Failed Tests Details\n\n"
            for step in failed_tests:
                results += f"#### {step.get('name', 'Unknown Test')}\n"
                results += f"- **Error:** {step.get('error', 'Unknown error')}\n"
                if step.get('data', {}).get('exception'):
                    results += f"- **Exception:** {step['data']['exception']}\n"
                results += "\n"
        
        self.report_sections.append(results)
    
    def _add_benchmark_results(self, test_results: Dict[str, Any]):
        """Add benchmark results section."""
        benchmark_results = """## Benchmark Results

"""
        
        # Look for benchmark data in test results
        benchmark_data = test_results.get('benchmark_results')
        if benchmark_data:
            benchmark_results += f"""### Prompting Benchmark

| Category | Prompts Tested | Success Rate | Avg Generation Time |
|----------|----------------|--------------|-------------------|
"""
            
            for category, data in benchmark_data.items():
                if isinstance(data, dict):
                    success_rate = data.get('success_rate', 0) * 100
                    avg_time = data.get('avg_generation_time', 0)
                    num_prompts = data.get('total_prompts', 0)
                    
                    benchmark_results += f"| **{category}** | {num_prompts} | {success_rate:.1f}% | {avg_time:.2f}s |\n"
            
            benchmark_results += "\n"
        
        else:
            benchmark_results += "*No benchmark data available.*\n\n"
        
        self.report_sections.append(benchmark_results)
    
    def _add_performance_metrics(self, test_results: Dict[str, Any]):
        """Add performance metrics section."""
        performance = """## Performance Metrics

"""
        
        # Extract performance data
        perf_step = next((step for step in test_results.get('test_steps', []) 
                         if step.get('name') == 'Performance Metrics'), None)
        
        if perf_step and perf_step.get('data', {}).get('metrics'):
            metrics = perf_step['data']['metrics']
            
            performance += f"""### Model Characteristics

| Metric | Value |
|--------|-------|
"""
            
            for key, value in metrics.items():
                performance += f"| **{key.replace('_', ' ').title()}** | {value} |\n"
            
            performance += "\n"
        
        # Add generation performance if available
        generation_step = next((step for step in test_results.get('test_steps', []) 
                               if step.get('name') == 'Basic Generation'), None)
        
        if generation_step and generation_step.get('data'):
            gen_data = generation_step['data']
            if gen_data.get('generation_time'):
                performance += f"""### Generation Performance

- **Generation Time:** {gen_data['generation_time']:.2f} seconds
- **Images Generated:** {len(gen_data.get('images', []))}
"""
        
        self.report_sections.append(performance)
    
    def _add_quality_assessment(self, test_results: Dict[str, Any]):
        """Add quality assessment section."""
        quality = """## Quality Assessment

"""
        
        quality_step = next((step for step in test_results.get('test_steps', []) 
                            if step.get('name') == 'Quality Assessment'), None)
        
        if quality_step and quality_step.get('data', {}).get('quality_metrics'):
            quality_metrics = quality_step['data']['quality_metrics']
            
            quality += f"""### Image Quality Metrics

| Metric | Value |
|--------|-------|
| **Images Generated** | {quality_metrics.get('num_images', 0)} |
| **Sample Resolution** | {quality_metrics.get('sample_resolution', 'Unknown')} |
"""
            
            if quality_metrics.get('sample_image_info'):
                img_info = quality_metrics['sample_image_info']
                quality += f"| **Image Mode** | {img_info.get('mode', 'Unknown')} |\n"
                quality += f"| **Image Format** | {img_info.get('format', 'Unknown')} |\n"
            
            quality += "\n"
        else:
            quality += "*No quality assessment data available.*\n\n"
        
        self.report_sections.append(quality)
    
    def _add_generated_images(self, test_results: Dict[str, Any], output_dir: str):
        """Add generated images section."""
        images_section = """## Generated Images

"""
        
        # Find generated images
        output_images = test_results.get('output_images', [])
        
        if output_images:
            images_section += "The following images were generated during testing:\n\n"
            
            for i, image_path in enumerate(output_images):
                if os.path.exists(image_path):
                    # Create relative path for the report
                    rel_path = os.path.relpath(image_path, output_dir)
                    images_section += f"### Image {i+1}\n\n"
                    images_section += f"![Generated Image {i+1}]({rel_path})\n\n"
                    images_section += f"*Path: `{image_path}`*\n\n"
        else:
            images_section += "*No images were generated during testing.*\n\n"
        
        self.report_sections.append(images_section)
    
    def _add_recommendations(self, test_results: Dict[str, Any]):
        """Add recommendations section."""
        recommendations = """## Recommendations

"""
        
        if self.metadata['success']:
            recommendations += """### ✅ Model is Ready for Use

The model has passed all critical tests and is ready for production use.

**Recommended Usage:**
- Use appropriate hardware based on memory requirements
- Monitor generation quality for your specific use cases
- Consider the model's strengths and limitations for your applications

"""
        else:
            recommendations += """### ❌ Issues Require Attention

The model failed one or more critical tests and requires attention before use.

**Immediate Actions Required:**
"""
            
            error = test_results.get('error', 'Unknown error')
            recommendations += f"- **Primary Issue:** {error}\n"
            
            # Add specific recommendations based on error type
            if 'detection' in error.lower():
                recommendations += "- Verify model file integrity\n"
                recommendations += "- Check model format compatibility\n"
            elif 'loading' in error.lower():
                recommendations += "- Ensure required dependencies are installed\n"
                recommendations += "- Check hardware compatibility\n"
            elif 'memory' in error.lower():
                recommendations += "- Increase available RAM/VRAM\n"
                recommendations += "- Consider model optimization techniques\n"
        
        self.report_sections.append(recommendations)
    
    def _add_technical_details(self, test_results: Dict[str, Any]):
        """Add technical details section."""
        technical = """## Technical Details

### Test Environment
- **Python Version:** {python_version}
- **PyTorch Version:** {torch_version}
- **CUDA Available:** {cuda_available}
- **Test Timestamp:** {timestamp}

### Raw Test Data
```json
{raw_data}
```

""".format(
            python_version="Unknown",
            torch_version="Unknown", 
            cuda_available="Unknown",
            timestamp=self.metadata['test_timestamp'],
            raw_data=json.dumps(test_results, indent=2, default=str)
        )
        
        self.report_sections.append(technical)
    
    def _add_footer(self):
        """Add report footer."""
        footer = f"""---

**Report Generated by:** Qwen Pruner Test Suite  
**Generated At:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Model Tested:** {self.metadata['model_name']}  

*This report was automatically generated from test results.*
"""
        self.report_sections.append(footer)
    
    def embed_image_as_base64(self, image_path: str, max_width: int = 800) -> str:
        """
        Embed an image as base64 data URI.
        
        Args:
            image_path: Path to the image
            max_width: Maximum width for resizing
            
        Returns:
            Base64 data URI string
        """
        try:
            with Image.open(image_path) as img:
                # Resize if too large
                if img.width > max_width:
                    ratio = max_width / img.width
                    new_height = int(img.height * ratio)
                    img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
                
                # Convert to base64
                buffer = BytesIO()
                img.save(buffer, format='PNG')
                img_base64 = base64.b64encode(buffer.getvalue()).decode()
                
                return f"data:image/png;base64,{img_base64}"
        except Exception as e:
            return f"Error loading image: {e}"
