#!/usr/bin/env python3
"""
Image generation utilities using diffusers pipelines.
Provides actual image generation capabilities for testing pruned models.
"""

import os
import torch
import time
from typing import Dict, Any, List, Optional, Tuple
from PIL import Image
import numpy as np


class DiffusersImageGenerator:
    """Handles actual image generation using diffusers pipelines."""
    
    def __init__(self, device: str = "auto"):
        self.device = device if device != "auto" else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.pipeline = None
        self.model_type = None
        self.pipeline_type = None
        
    def load_pipeline_from_model(self, model_path: str, model_type: str = "sdxl") -> Dict[str, Any]:
        """
        Load a diffusers pipeline from a model file.
        
        Args:
            model_path: Path to the model file
            model_type: Type of model ('sdxl', 'sd', 'auto')
            
        Returns:
            Dictionary with loading results
        """
        result = {
            'success': False,
            'pipeline_loaded': False,
            'model_type': model_type,
            'error': None
        }
        
        try:
            if model_type == "auto":
                model_type = self._detect_model_type(model_path)
            
            result['model_type'] = model_type
            
            if model_type == "sdxl":
                success = self._load_sdxl_pipeline(model_path)
            elif model_type == "sd":
                success = self._load_sd_pipeline(model_path)
            else:
                # Try to load as a general diffusion model
                success = self._load_generic_pipeline(model_path)
            
            result['success'] = success
            result['pipeline_loaded'] = success
            
            if success:
                result['device'] = str(self.device)
                result['pipeline_type'] = self.pipeline_type
            else:
                result['error'] = "Failed to load pipeline"
                
        except Exception as e:
            result['error'] = f"Pipeline loading failed: {e}"
            result['success'] = False
        
        return result
    
    def _detect_model_type(self, model_path: str) -> str:
        """Detect model type from filename."""
        filename = os.path.basename(model_path).lower()
        if 'sdxl' in filename:
            return 'sdxl'
        elif any(indicator in filename for indicator in ['stable-diffusion', 'sd-']):
            return 'sd'
        else:
            return 'sdxl'  # Default to SDXL
    
    def _load_sdxl_pipeline(self, model_path: str) -> bool:
        """Load SDXL pipeline."""
        try:
            from diffusers import StableDiffusionXLPipeline, DiffusionPipeline
            
            # Try to load as a full pipeline first
            try:
                self.pipeline = StableDiffusionXLPipeline.from_single_file(
                    model_path,
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                    use_safetensors=True
                )
                self.pipeline_type = "sdxl"
            except:
                # Try as general diffusion pipeline
                self.pipeline = DiffusionPipeline.from_single_file(
                    model_path,
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                    use_safetensors=True
                )
                self.pipeline_type = "generic"
            
            self.pipeline = self.pipeline.to(self.device)
            
            # Enable memory efficient attention if available
            try:
                self.pipeline.enable_attention_slicing()
                self.pipeline.enable_model_cpu_offload()
            except:
                pass  # Not all pipelines support these optimizations
            
            return True
            
        except ImportError:
            print("Warning: diffusers library not available")
            return False
        except Exception as e:
            print(f"Failed to load SDXL pipeline: {e}")
            return False
    
    def _load_sd_pipeline(self, model_path: str) -> bool:
        """Load standard Stable Diffusion pipeline."""
        try:
            from diffusers import StableDiffusionPipeline
            
            self.pipeline = StableDiffusionPipeline.from_single_file(
                model_path,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                use_safetensors=True
            )
            self.pipeline = self.pipeline.to(self.device)
            self.pipeline_type = "sd"
            
            # Enable optimizations
            try:
                self.pipeline.enable_attention_slicing()
            except:
                pass
            
            return True
            
        except ImportError:
            print("Warning: diffusers library not available")
            return False
        except Exception as e:
            print(f"Failed to load SD pipeline: {e}")
            return False
    
    def _load_generic_pipeline(self, model_path: str) -> bool:
        """Load as generic diffusion pipeline."""
        try:
            from diffusers import DiffusionPipeline
            
            self.pipeline = DiffusionPipeline.from_single_file(
                model_path,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                use_safetensors=True
            )
            self.pipeline = self.pipeline.to(self.device)
            self.pipeline_type = "generic"
            
            return True
            
        except ImportError:
            return False
        except Exception as e:
            print(f"Failed to load generic pipeline: {e}")
            return False
    
    def generate_image(self, prompt: str, negative_prompt: str = "", 
                      width: int = 512, height: int = 512, num_inference_steps: int = 20,
                      guidance_scale: float = 7.5, seed: Optional[int] = None) -> Dict[str, Any]:
        """
        Generate an image from a text prompt.
        
        Args:
            prompt: Text prompt for generation
            negative_prompt: Negative prompt
            width: Image width
            height: Image height
            num_inference_steps: Number of denoising steps
            guidance_scale: Guidance scale for generation
            seed: Random seed for reproducibility
            
        Returns:
            Dictionary with generation results
        """
        result = {
            'success': False,
            'prompt': prompt,
            'negative_prompt': negative_prompt,
            'generation_params': {
                'width': width,
                'height': height,
                'num_inference_steps': num_inference_steps,
                'guidance_scale': guidance_scale,
                'seed': seed
            },
            'image': None,
            'generation_time': 0,
            'error': None
        }
        
        if not self.pipeline:
            result['error'] = "No pipeline loaded"
            return result
        
        try:
            # Set seed if provided
            if seed is not None:
                torch.manual_seed(seed)
            
            # Prepare generation arguments
            generation_kwargs = {
                'prompt': prompt,
                'width': width,
                'height': height,
                'num_inference_steps': num_inference_steps,
                'guidance_scale': guidance_scale,
            }
            
            # Add negative prompt if provided
            if negative_prompt:
                generation_kwargs['negative_prompt'] = negative_prompt
            
            # Generate image
            start_time = time.time()
            output = self.pipeline(**generation_kwargs)
            generation_time = time.time() - start_time
            
            # Extract image
            if hasattr(output, 'images') and output.images:
                image = output.images[0]
                result['image'] = image
                result['success'] = True
                result['generation_time'] = generation_time
            else:
                result['error'] = "No image generated"
                
        except Exception as e:
            result['error'] = f"Image generation failed: {e}"
        
        return result
    
    def generate_batch(self, prompts: List[str], output_dir: str, **kwargs) -> Dict[str, Any]:
        """
        Generate multiple images from a list of prompts.
        
        Args:
            prompts: List of text prompts
            output_dir: Directory to save generated images
            **kwargs: Additional generation parameters
            
        Returns:
            Dictionary with batch generation results
        """
        result = {
            'success': False,
            'total_prompts': len(prompts),
            'successful_generations': 0,
            'failed_generations': 0,
            'generated_images': [],
            'generation_times': [],
            'errors': []
        }
        
        os.makedirs(output_dir, exist_ok=True)
        
        for i, prompt in enumerate(prompts):
            try:
                # Generate image
                gen_result = self.generate_image(prompt, **kwargs)
                
                if gen_result['success']:
                    # Save image
                    image_filename = f"generated_{i:03d}_{prompt[:30].replace(' ', '_')}.png"
                    image_path = os.path.join(output_dir, image_filename)
                    
                    if gen_result['image']:
                        gen_result['image'].save(image_path)
                        result['generated_images'].append(image_path)
                        result['successful_generations'] += 1
                        result['generation_times'].append(gen_result['generation_time'])
                else:
                    result['failed_generations'] += 1
                    result['errors'].append(f"Prompt {i}: {gen_result.get('error', 'Unknown error')}")
                    
            except Exception as e:
                result['failed_generations'] += 1
                result['errors'].append(f"Prompt {i}: {str(e)}")
        
        result['success'] = result['successful_generations'] > 0
        result['success_rate'] = result['successful_generations'] / len(prompts) if prompts else 0
        result['avg_generation_time'] = np.mean(result['generation_times']) if result['generation_times'] else 0
        
        return result
    
    def cleanup(self):
        """Clean up resources."""
        if self.pipeline:
            del self.pipeline
            self.pipeline = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
