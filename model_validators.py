#!/usr/bin/env python3
"""
Model detection and validation utilities.
Provides functions for detecting model types and validating model files.
"""

import os
from typing import Dict, Any, Optional


def is_stable_diffusion_model(model_path: str) -> bool:
    """
    Check if the model is a Stable Diffusion model based on filename patterns.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        True if it appears to be a Stable Diffusion model
    """
    if not isinstance(model_path, str):
        return False
        
    model_name = os.path.basename(model_path).lower()
    sd_indicators = ['sdxl', 'stable-diffusion', 'sd-', 'diffusion']
    return any(indicator in model_name for indicator in sd_indicators)


def detect_model_type(model_path: str) -> Dict[str, Any]:
    """
    Detect the type of model based on filename and file analysis.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with model type information
    """
    result = {
        'model_type': 'unknown',
        'pipeline_type': 'unknown',
        'confidence': 0.0,
        'indicators': []
    }
    
    if not os.path.exists(model_path):
        result['error'] = "Model file does not exist"
        return result
    
    model_name = os.path.basename(model_path).lower()
    
    # Check for SDXL indicators
    if 'sdxl' in model_name:
        result['model_type'] = 'stable_diffusion'
        result['pipeline_type'] = 'sdxl'
        result['confidence'] = 0.9
        result['indicators'].append('sdxl_in_filename')
    
    # Check for standard SD indicators
    elif any(indicator in model_name for indicator in ['stable-diffusion', 'sd-', 'diffusion']):
        result['model_type'] = 'stable_diffusion'
        result['pipeline_type'] = 'sd'
        result['confidence'] = 0.8
        result['indicators'].append('sd_in_filename')
    
    # Check file extension
    if model_path.endswith('.safetensors'):
        result['indicators'].append('safetensors_format')
        result['confidence'] += 0.1
    elif model_path.endswith('.ckpt'):
        result['indicators'].append('checkpoint_format')
        result['confidence'] += 0.1
    
    return result


def validate_model_file(model_path: str) -> Dict[str, Any]:
    """
    Validate a model file for basic integrity and readability.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with validation results
    """
    result = {
        'success': False,
        'file_exists': False,
        'file_size_mb': 0.0,
        'readable': False,
        'format': 'unknown',
        'error': None
    }
    
    try:
        # Check if file exists
        if not os.path.exists(model_path):
            result['error'] = "File does not exist"
            return result
        
        result['file_exists'] = True
        
        # Get file size
        file_size = os.path.getsize(model_path)
        result['file_size_mb'] = round(file_size / (1024 * 1024), 2)
        
        # Determine format
        if model_path.endswith('.safetensors'):
            result['format'] = 'safetensors'
        elif model_path.endswith('.ckpt'):
            result['format'] = 'checkpoint'
        elif model_path.endswith('.pt'):
            result['format'] = 'pytorch'
        else:
            result['format'] = 'unknown'
        
        # Try to validate based on format
        if result['format'] == 'safetensors':
            result.update(_validate_safetensors(model_path))
        elif result['format'] == 'checkpoint':
            result.update(_validate_checkpoint(model_path))
        else:
            # For unknown formats, just check if it's readable
            try:
                with open(model_path, 'rb') as f:
                    f.read(1024)  # Read first 1KB
                result['readable'] = True
                result['success'] = True
            except Exception as e:
                result['error'] = f"Cannot read file: {e}"
        
    except Exception as e:
        result['error'] = f"Validation error: {e}"
    
    return result


def _validate_safetensors(model_path: str) -> Dict[str, Any]:
    """Validate a safetensors file."""
    result = {
        'readable': False,
        'header_size': None,
        'success': False
    }
    
    try:
        # Try to load with safetensors library
        try:
            import safetensors.torch
            with open(model_path, 'rb') as f:
                header_size = int.from_bytes(f.read(8), 'little')
                result['header_size'] = header_size
                result['readable'] = True
                result['success'] = True
        except ImportError:
            # Fallback: just check if we can read the header
            with open(model_path, 'rb') as f:
                header_size = int.from_bytes(f.read(8), 'little')
                result['header_size'] = header_size
                result['readable'] = True
                result['success'] = True
    except Exception as e:
        result['error'] = f"Safetensors validation failed: {e}"
    
    return result


def _validate_checkpoint(model_path: str) -> Dict[str, Any]:
    """Validate a PyTorch checkpoint file."""
    result = {
        'readable': False,
        'success': False
    }
    
    try:
        import torch
        checkpoint = torch.load(model_path, map_location='cpu')
        result['readable'] = True
        result['success'] = True
        
        # Add some basic info about the checkpoint
        if isinstance(checkpoint, dict):
            result['keys'] = list(checkpoint.keys())
            if 'state_dict' in checkpoint:
                result['has_state_dict'] = True
    except Exception as e:
        result['error'] = f"Checkpoint validation failed: {e}"
    
    return result


def analyze_memory_requirements(model_path: str) -> Dict[str, Any]:
    """
    Analyze memory requirements for loading the model.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Dictionary with memory analysis
    """
    result = {
        'success': False,
        'file_size_mb': 0.0,
        'estimated_ram_mb': 0.0,
        'estimated_vram_mb': 0.0,
        'recommendations': []
    }
    
    try:
        if not os.path.exists(model_path):
            result['error'] = "File does not exist"
            return result
        
        file_size = os.path.getsize(model_path)
        file_size_mb = file_size / (1024 * 1024)
        result['file_size_mb'] = round(file_size_mb, 2)
        
        # Estimate memory requirements (rough estimates)
        # Models typically need 2-4x their file size in RAM/VRAM when loaded
        estimated_ram = file_size_mb * 3
        estimated_vram = file_size_mb * 2.5
        
        result['estimated_ram_mb'] = round(estimated_ram, 2)
        result['estimated_vram_mb'] = round(estimated_vram, 2)
        
        # Add recommendations based on size
        if file_size_mb > 2000:  # > 2GB
            result['recommendations'].append("Large model - consider using CPU offloading")
        if file_size_mb > 4000:  # > 4GB
            result['recommendations'].append("Very large model - ensure sufficient VRAM")
        if file_size_mb < 500:   # < 500MB
            result['recommendations'].append("Small model - should run on most systems")
        
        result['success'] = True
        
    except Exception as e:
        result['error'] = f"Memory analysis failed: {e}"
    
    return result
