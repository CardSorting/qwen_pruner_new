#!/usr/bin/env python3
"""
Image generation and manipulation utilities for testing.
Provides functions for creating test patterns and image processing.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from typing import Tuple


def generate_test_pattern(width: int, height: int, pattern_type: str = "gradient") -> Image.Image:
    """
    Generate a test pattern image for testing purposes.
    
    Args:
        width: Image width in pixels
        height: Image height in pixels
        pattern_type: Type of pattern to generate ("gradient", "checkerboard", "solid")
        
    Returns:
        PIL Image object with the test pattern
    """
    if pattern_type == "gradient":
        return _generate_gradient_pattern(width, height)
    elif pattern_type == "checkerboard":
        return _generate_checkerboard_pattern(width, height)
    elif pattern_type == "solid":
        return _generate_solid_pattern(width, height)
    else:
        return _generate_gradient_pattern(width, height)


def _generate_gradient_pattern(width: int, height: int) -> Image.Image:
    """Generate a colorful gradient test pattern."""
    array = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Create gradient
    for y in range(height):
        for x in range(width):
            array[y, x] = [
                int(255 * x / width),      # Red gradient left to right
                int(255 * y / height),      # Green gradient top to bottom
                int(255 * (1 - x / width))  # Blue gradient right to left
            ]
    
    image = Image.fromarray(array)
    return _add_text_overlay(image, f"Pruning Test - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def _generate_checkerboard_pattern(width: int, height: int) -> Image.Image:
    """Generate a checkerboard test pattern."""
    array = np.zeros((height, width, 3), dtype=np.uint8)
    
    square_size = min(width, height) // 8
    for y in range(height):
        for x in range(width):
            square_x = x // square_size
            square_y = y // square_size
            
            if (square_x + square_y) % 2 == 0:
                array[y, x] = [255, 255, 255]  # White
            else:
                array[y, x] = [0, 0, 0]        # Black
    
    image = Image.fromarray(array)
    return _add_text_overlay(image, f"Checkerboard Test - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def _generate_solid_pattern(width: int, height: int) -> Image.Image:
    """Generate a solid color test pattern."""
    array = np.full((height, width, 3), [128, 128, 128], dtype=np.uint8)  # Gray
    image = Image.fromarray(array)
    return _add_text_overlay(image, f"Solid Test - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def _add_text_overlay(image: Image.Image, text: str) -> Image.Image:
    """
    Add text overlay to an image with background.
    
    Args:
        image: PIL Image to add text to
        text: Text to add
        
    Returns:
        Image with text overlay
    """
    draw = ImageDraw.Draw(image)
    
    # Try to use a basic font, fallback to default if not available
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 16)
        except:
            font = ImageFont.load_default()
    
    # Calculate text size
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    
    # Draw background rectangle with some padding
    padding = 5
    bg_rect = [
        (10, 10), 
        (10 + text_width + 2 * padding, 10 + text_height + 2 * padding)
    ]
    draw.rectangle(bg_rect, fill=(0, 0, 0, 128))
    
    # Draw text
    draw.text((10 + padding, 10 + padding), text, fill=(255, 255, 255), font=font)
    
    return image


def save_test_image(image: Image.Image, output_path: str, quality: int = 95) -> bool:
    """
    Save a test image to disk.
    
    Args:
        image: PIL Image to save
        output_path: Path where to save the image
        quality: JPEG quality (1-100)
        
    Returns:
        True if saved successfully, False otherwise
    """
    try:
        # Ensure directory exists
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save image
        if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
            image.save(output_path, 'JPEG', quality=quality)
        else:
            image.save(output_path)
        
        return True
    except Exception as e:
        print(f"Error saving image to {output_path}: {e}")
        return False


def get_image_info(image: Image.Image) -> dict:
    """
    Get basic information about an image.
    
    Args:
        image: PIL Image to analyze
        
    Returns:
        Dictionary with image information
    """
    return {
        'size': image.size,
        'mode': image.mode,
        'format': getattr(image, 'format', 'Unknown'),
        'width': image.width,
        'height': image.height
    }
