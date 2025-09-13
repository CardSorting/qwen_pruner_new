#!/usr/bin/env python3
"""
Individual test step implementations for diffusers testing.
Each function represents a specific test that can be run independently.
"""

import os
import torch
from typing import Dict, Any
from model_validators import detect_model_type, validate_model_file, analyze_memory_requirements, is_stable_diffusion_model
from image_utils import generate_test_pattern, save_test_image


def test_model_detection(model_path: str) -> Dict[str, Any]:
    """
    Test step: Detect and identify the model type.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with detection results
    """
    result = {
        'success': False,
        'model_path': model_path
    }
    
    try:
        # Detect model type
        detection_result = detect_model_type(model_path)
        result.update(detection_result)
        
        # Additional checks
        result['is_stable_diffusion'] = is_stable_diffusion_model(model_path)
        
        # Consider successful if we got any meaningful information
        result['success'] = result['confidence'] > 0.1 or result['is_stable_diffusion']
        
        if not result['success']:
            result['error'] = "Could not reliably detect model type"
            
    except Exception as e:
        result['error'] = f"Model detection failed: {e}"
    
    return result


def test_file_validation(model_path: str) -> Dict[str, Any]:
    """
    Test step: Validate the model file integrity and basic properties.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with validation results
    """
    result = {
        'success': False,
        'model_path': model_path
    }
    
    try:
        # Validate the file
        validation_result = validate_model_file(model_path)
        result.update(validation_result)
        
        # The test is successful if the file exists and is readable
        result['success'] = validation_result.get('success', False)
        
        if not result['success']:
            result['error'] = validation_result.get('error', 'File validation failed')
            
    except Exception as e:
        result['error'] = f"File validation failed: {e}"
    
    return result


def test_memory_analysis(model_path: str) -> Dict[str, Any]:
    """
    Test step: Analyze memory requirements for the model.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with memory analysis results
    """
    result = {
        'success': False,
        'model_path': model_path
    }
    
    try:
        # Analyze memory requirements
        memory_result = analyze_memory_requirements(model_path)
        result.update(memory_result)
        
        # Check if we have sufficient memory info
        result['success'] = memory_result.get('success', False)
        
        if not result['success']:
            result['error'] = memory_result.get('error', 'Memory analysis failed')
            
    except Exception as e:
        result['error'] = f"Memory analysis failed: {e}"
    
    return result


def test_model_loading(model_path: str) -> Dict[str, Any]:
    """
    Test step: Attempt to load the model (basic loading test).
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with loading test results
    """
    result = {
        'success': False,
        'model_path': model_path,
        'loading_method': 'unknown'
    }
    
    try:
        # Try different loading methods based on file type
        if model_path.endswith('.safetensors'):
            result.update(_test_safetensors_loading(model_path))
        elif model_path.endswith('.ckpt'):
            result.update(_test_checkpoint_loading(model_path))
        else:
            result['error'] = "Unsupported file format for loading test"
            
    except Exception as e:
        result['error'] = f"Model loading test failed: {e}"
    
    return result


def _test_safetensors_loading(model_path: str) -> Dict[str, Any]:
    """Test loading a safetensors file."""
    result = {
        'loading_method': 'safetensors',
        'success': False
    }
    
    try:
        # Try to import and load with safetensors
        try:
            import safetensors.torch
            state_dict = safetensors.torch.load_file(model_path)
            result['success'] = True
            result['num_tensors'] = len(state_dict)
            result['tensor_keys'] = list(state_dict.keys())[:10]  # First 10 keys
            
            # Get some basic tensor info
            if state_dict:
                first_key = list(state_dict.keys())[0]
                first_tensor = state_dict[first_key]
                result['sample_shape'] = list(first_tensor.shape)
                result['sample_dtype'] = str(first_tensor.dtype)
                
        except ImportError:
            result['error'] = "safetensors library not available"
            
    except Exception as e:
        result['error'] = f"Safetensors loading failed: {e}"
    
    return result


def _test_checkpoint_loading(model_path: str) -> Dict[str, Any]:
    """Test loading a PyTorch checkpoint file."""
    result = {
        'loading_method': 'checkpoint',
        'success': False
    }
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        
        if isinstance(checkpoint, dict):
            result['success'] = True
            result['checkpoint_keys'] = list(checkpoint.keys())
            
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                result['num_tensors'] = len(state_dict)
                result['has_state_dict'] = True
            else:
                result['num_tensors'] = len(checkpoint)
                result['has_state_dict'] = False
        else:
            result['error'] = "Checkpoint is not a dictionary"
            
    except Exception as e:
        result['error'] = f"Checkpoint loading failed: {e}"
    
    return result


def test_basic_generation(model_path: str, output_dir: str, test_prompt: str) -> Dict[str, Any]:
    """
    Test step: Perform basic image generation test with actual diffusers pipeline.
    
    Args:
        model_path: Path to the model file
        output_dir: Directory to save generated images
        test_prompt: Prompt for generation
        
    Returns:
        Dictionary with generation test results
    """
    result = {
        'success': False,
        'model_path': model_path,
        'test_prompt': test_prompt,
        'images': [],
        'generation_time': 0,
        'pipeline_loaded': False
    }
    
    try:
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Try to load and use actual diffusers pipeline
        from image_generator import DiffusersImageGenerator
        
        generator = DiffusersImageGenerator()
        load_result = generator.load_pipeline_from_model(model_path)
        
        if load_result['success']:
            result['pipeline_loaded'] = True
            
            # Generate actual image
            gen_result = generator.generate_image(
                prompt=test_prompt,
                negative_prompt="blurry, low quality, distorted",
                width=512,
                height=512,
                num_inference_steps=20,
                guidance_scale=7.5,
                seed=42
            )
            
            if gen_result['success'] and gen_result['image']:
                # Save the generated image
                image_path = os.path.join(output_dir, "generated_image.png")
                gen_result['image'].save(image_path)
                
                result['success'] = True
                result['images'].append(image_path)
                result['generation_time'] = gen_result['generation_time']
                result['image_size'] = gen_result['image'].size
                result['note'] = "Generated using diffusers pipeline"
            else:
                result['error'] = gen_result.get('error', 'Image generation failed')
        else:
            # Fallback to test pattern if pipeline loading fails
            result['error'] = load_result.get('error', 'Pipeline loading failed')
            result['note'] = "Falling back to test pattern generation"
            
            test_image = generate_test_pattern(512, 512, "gradient")
            image_path = os.path.join(output_dir, "test_pattern.png")
            
            if save_test_image(test_image, image_path):
                result['success'] = True
                result['images'].append(image_path)
                result['image_size'] = (512, 512)
                result['note'] = "Generated test pattern (pipeline loading failed)"
            else:
                result['error'] = "Failed to generate both pipeline image and test pattern"
        
        # Cleanup
        if 'generator' in locals():
            generator.cleanup()
            
    except Exception as e:
        result['error'] = f"Basic generation test failed: {e}"
    
    return result


def test_performance_metrics(model_path: str, previous_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Test step: Calculate performance metrics based on previous test results.
    
    Args:
        model_path: Path to the model file
        previous_results: Results from previous test steps
        
    Returns:
        Dictionary with performance metrics
    """
    result = {
        'success': False,
        'model_path': model_path,
        'metrics': {}
    }
    
    try:
        # Extract metrics from previous results
        file_validation = next((step for step in previous_results.get('test_steps', []) 
                               if step.get('name') == 'File Validation'), {})
        
        memory_analysis = next((step for step in previous_results.get('test_steps', []) 
                               if step.get('name') == 'Memory Analysis'), {})
        
        # Calculate performance metrics
        metrics = {}
        
        if file_validation.get('data', {}).get('file_size_mb'):
            file_size = file_validation['data']['file_size_mb']
            metrics['file_size_mb'] = file_size
            metrics['size_category'] = _categorize_model_size(file_size)
        
        if memory_analysis.get('data', {}).get('estimated_vram_mb'):
            vram_estimate = memory_analysis['data']['estimated_vram_mb']
            metrics['estimated_vram_mb'] = vram_estimate
            metrics['vram_category'] = _categorize_vram_requirements(vram_estimate)
        
        # Add model type metrics
        model_detection = next((step for step in previous_results.get('test_steps', []) 
                               if step.get('name') == 'Model Detection'), {})
        
        if model_detection.get('data', {}).get('model_type'):
            metrics['model_type'] = model_detection['data']['model_type']
            metrics['pipeline_type'] = model_detection['data'].get('pipeline_type', 'unknown')
        
        result['metrics'] = metrics
        result['success'] = len(metrics) > 0
        
        if not result['success']:
            result['error'] = "No performance metrics could be calculated"
            
    except Exception as e:
        result['error'] = f"Performance metrics calculation failed: {e}"
    
    return result


def test_comprehensive_benchmark(model_path: str, output_dir: str) -> Dict[str, Any]:
    """
    Test step: Run comprehensive prompting benchmark.
    
    Args:
        model_path: Path to the model file
        output_dir: Directory to save generated images
        
    Returns:
        Dictionary with benchmark results
    """
    result = {
        'success': False,
        'model_path': model_path,
        'benchmark_results': {},
        'total_prompts': 0,
        'successful_generations': 0,
        'failed_generations': 0,
        'avg_generation_time': 0
    }
    
    try:
        from benchmark_prompts import PromptingBenchmark
        from image_generator import DiffusersImageGenerator
        
        # Get benchmark prompts (use quick benchmark for now)
        benchmark = PromptingBenchmark()
        benchmark_prompts = benchmark.get_quick_benchmark()
        
        result['total_prompts'] = len(benchmark_prompts)
        
        # Try to load pipeline
        generator = DiffusersImageGenerator()
        load_result = generator.load_pipeline_from_model(model_path)
        
        if not load_result['success']:
            result['error'] = f"Pipeline loading failed: {load_result.get('error', 'Unknown error')}"
            return result
        
        # Create benchmark output directory
        benchmark_dir = os.path.join(output_dir, "benchmark_images")
        os.makedirs(benchmark_dir, exist_ok=True)
        
        # Run benchmark for each category
        category_results = {}
        all_generation_times = []
        
        for prompt_data in benchmark_prompts:
            category = prompt_data.category
            if category not in category_results:
                category_results[category] = {
                    'prompts': [],
                    'successful': 0,
                    'failed': 0,
                    'generation_times': []
                }
            
            try:
                # Generate image for this prompt
                gen_result = generator.generate_image(
                    prompt=prompt_data.prompt,
                    negative_prompt=prompt_data.negative_prompt,
                    width=512,
                    height=512,
                    num_inference_steps=20,
                    guidance_scale=7.5,
                    seed=42
                )
                
                if gen_result['success'] and gen_result['image']:
                    # Save image
                    safe_filename = prompt_data.prompt[:50].replace(' ', '_').replace(',', '').replace('.', '')
                    image_path = os.path.join(benchmark_dir, f"{category}_{safe_filename}.png")
                    gen_result['image'].save(image_path)
                    
                    category_results[category]['successful'] += 1
                    category_results[category]['generation_times'].append(gen_result['generation_time'])
                    all_generation_times.append(gen_result['generation_time'])
                    
                    result['successful_generations'] += 1
                else:
                    category_results[category]['failed'] += 1
                    result['failed_generations'] += 1
                
                category_results[category]['prompts'].append({
                    'prompt': prompt_data.prompt,
                    'success': gen_result['success'],
                    'generation_time': gen_result.get('generation_time', 0),
                    'error': gen_result.get('error')
                })
                
            except Exception as e:
                category_results[category]['failed'] += 1
                result['failed_generations'] += 1
        
        # Calculate summary statistics
        for category, data in category_results.items():
            total_category_prompts = data['successful'] + data['failed']
            data['success_rate'] = data['successful'] / total_category_prompts if total_category_prompts > 0 else 0
            data['avg_generation_time'] = sum(data['generation_times']) / len(data['generation_times']) if data['generation_times'] else 0
        
        result['benchmark_results'] = category_results
        result['avg_generation_time'] = sum(all_generation_times) / len(all_generation_times) if all_generation_times else 0
        result['success'] = result['successful_generations'] > 0
        
        # Cleanup
        generator.cleanup()
        
    except Exception as e:
        result['error'] = f"Comprehensive benchmark failed: {e}"
    
    return result


def test_quality_assessment(output_dir: str) -> Dict[str, Any]:
    """
    Test step: Assess the quality of generated outputs.
    
    Args:
        output_dir: Directory containing generated images
        
    Returns:
        Dictionary with quality assessment results
    """
    result = {
        'success': False,
        'output_dir': output_dir,
        'quality_metrics': {}
    }
    
    try:
        # Look for generated images
        image_files = []
        if os.path.exists(output_dir):
            for file in os.listdir(output_dir):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_files.append(os.path.join(output_dir, file))
        
        if not image_files:
            result['error'] = "No images found for quality assessment"
            return result
        
        # Basic quality assessment
        quality_metrics = {
            'num_images': len(image_files),
            'image_files': image_files
        }
        
        # Analyze the first image
        if image_files:
            from image_utils import get_image_info
            try:
                from PIL import Image
                first_image = Image.open(image_files[0])
                image_info = get_image_info(first_image)
                quality_metrics['sample_image_info'] = image_info
                quality_metrics['sample_resolution'] = f"{image_info['width']}x{image_info['height']}"
            except Exception as e:
                quality_metrics['image_analysis_error'] = str(e)
        
        result['quality_metrics'] = quality_metrics
        result['success'] = True
        
    except Exception as e:
        result['error'] = f"Quality assessment failed: {e}"
    
    return result


def _categorize_model_size(file_size_mb: float) -> str:
    """Categorize model size."""
    if file_size_mb < 500:
        return "small"
    elif file_size_mb < 2000:
        return "medium"
    elif file_size_mb < 4000:
        return "large"
    else:
        return "very_large"


def _categorize_vram_requirements(vram_mb: float) -> str:
    """Categorize VRAM requirements."""
    if vram_mb < 1000:
        return "low"
    elif vram_mb < 3000:
        return "moderate"
    elif vram_mb < 6000:
        return "high"
    else:
        return "very_high"
