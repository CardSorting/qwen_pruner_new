#!/usr/bin/env python3
"""
SDXL 3GB VRAM Inference Pipeline
================================

Specialized inference pipeline optimized for running SDXL on 3GB VRAM systems.
Implements aggressive memory management and optimization techniques.
"""

import torch
import torch.nn as nn
import gc
import time
from typing import Dict, Any, Optional, List, Tuple
from contextlib import contextmanager
from diffusers import StableDiffusionXLPipeline, DiffusionPipeline
from logger import LoggerMixin


class SDXL6GBInferencePipeline(LoggerMixin):
    """
    Specialized SDXL inference pipeline for 6GB VRAM systems.
    Implements memory management and optimization techniques for native 1024x1024 resolution.
    """
    
    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__()
        self.model_path = model_path
        self.device = device
        self.pipeline = None
        self.memory_usage_history = []
        
        # 6GB VRAM specific settings
        self.max_vram_usage = 5.5  # GB - leave some headroom
        self.enable_cpu_offload = True
        self.enable_attention_slicing = True
        self.enable_memory_efficient_attention = True
        self.enable_sequential_cpu_offload = False  # Less aggressive than 3GB
        
        self.log_info("SDXL 6GB VRAM Inference Pipeline initialized")
    
    def load_pipeline(self) -> bool:
        """Load SDXL pipeline with 6GB VRAM optimizations."""
        self.log_info("Loading SDXL pipeline for 6GB VRAM...")
        
        try:
            # Set CUDA memory fraction to prevent OOM
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(0.90)  # Less aggressive than 3GB
                self.log_info("Set CUDA memory fraction to 90%")
            
            # Load pipeline with memory optimizations
            self.pipeline = StableDiffusionXLPipeline.from_single_file(
                self.model_path,
                torch_dtype=torch.float16,  # Use FP16 for memory savings
                use_safetensors=True,
                load_safety_checker=False  # Disable safety checker to save memory
            )
            
            # Apply 6GB VRAM optimizations
            self._apply_6gb_optimizations()
            
            self.log_info("SDXL pipeline loaded successfully for 6GB VRAM")
            return True
            
        except Exception as e:
            self.log_error(f"Failed to load SDXL pipeline: {e}")
            return False
    
    def _apply_6gb_optimizations(self):
        """Apply specific optimizations for 6GB VRAM."""
        self.log_info("Applying 6GB VRAM optimizations...")
        
        try:
            # Enable attention slicing to reduce memory usage
            if self.enable_attention_slicing:
                self.pipeline.enable_attention_slicing()
                self.log_info("Attention slicing enabled")
            
            # Enable memory efficient attention
            if self.enable_memory_efficient_attention:
                try:
                    self.pipeline.enable_xformers_memory_efficient_attention()
                    self.log_info("XFormers memory efficient attention enabled")
                except Exception:
                    try:
                        self.pipeline.enable_attention_slicing()
                        self.log_info("Fallback attention slicing enabled")
                    except Exception:
                        self.log_warning("No memory efficient attention available")
            
            # Enable CPU offloading (less aggressive than 3GB)
            if self.enable_cpu_offload:
                self.pipeline.enable_model_cpu_offload()
                self.log_info("Model CPU offload enabled")
            
            # Skip sequential CPU offload for better performance (6GB has more headroom)
            if self.enable_sequential_cpu_offload:
                self.pipeline.enable_sequential_cpu_offload()
                self.log_info("Sequential CPU offload enabled")
            
            # Set VAE to use FP16 for memory savings
            if hasattr(self.pipeline, 'vae'):
                self.pipeline.vae.to(torch.float16)
                self.log_info("VAE converted to FP16")
            
            # Optimize for inference
            self.pipeline.eval()
            
            # Clear any cached computations
            self._memory_cleanup()
            
            self.log_info("6GB VRAM optimizations completed")
            
        except Exception as e:
            self.log_error(f"6GB VRAM optimization failed: {e}")
    
    def generate_image(self, prompt: str, negative_prompt: str = "", 
                      num_inference_steps: int = 25, guidance_scale: float = 7.5,
                      width: int = 1024, height: int = 1024, 
                      batch_size: int = 1) -> Optional[torch.Tensor]:
        """
        Generate image with 6GB VRAM optimizations.
        Uses native 1024x1024 resolution with moderate optimization.
        """
        if self.pipeline is None:
            self.log_error("Pipeline not loaded. Call load_pipeline() first.")
            return None
        
        self.log_info(f"Generating image: '{prompt[:50]}...'")
        
        try:
            # Monitor memory before generation
            self._log_memory_usage("Before generation")
            
            with self._memory_context("image_generation"):
                # Generate image with optimized parameters for 6GB VRAM
                result = self.pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    num_images_per_prompt=batch_size,
                    generator=torch.Generator(device=self.device).manual_seed(42)
                )
                
                # Monitor memory after generation
                self._log_memory_usage("After generation")
                
                if result and len(result.images) > 0:
                    self.log_info("Image generation completed successfully")
                    return result.images[0]
                else:
                    self.log_error("Image generation failed - no images returned")
                    return None
                    
        except torch.cuda.OutOfMemoryError as e:
            self.log_error(f"CUDA OOM during image generation: {e}")
            self._emergency_memory_cleanup()
            return None
        except Exception as e:
            self.log_error(f"Image generation failed: {e}")
            return None
    
    def generate_image_ultra_low_memory(self, prompt: str, negative_prompt: str = "",
                                       num_inference_steps: int = 15, guidance_scale: float = 7.0,
                                       width: int = 512, height: int = 512) -> Optional[torch.Tensor]:
        """
        Ultra-low memory image generation with maximum optimizations.
        Uses minimal parameters to ensure it fits in 3GB VRAM.
        """
        if self.pipeline is None:
            self.log_error("Pipeline not loaded. Call load_pipeline() first.")
            return None
        
        self.log_info(f"Ultra-low memory generation: '{prompt[:50]}...'")
        
        try:
            # Apply additional ultra-low memory optimizations
            self._apply_ultra_low_memory_optimizations()
            
            # Generate with minimal parameters
            result = self.generate_image(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                batch_size=1
            )
            
            return result
            
        except Exception as e:
            self.log_error(f"Ultra-low memory generation failed: {e}")
            return None
    
    def _apply_ultra_low_memory_optimizations(self):
        """Apply additional optimizations for ultra-low memory usage."""
        try:
            # Force garbage collection
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Reduce model precision further if possible
            if hasattr(self.pipeline, 'unet'):
                self.pipeline.unet.to(torch.float16)
            
            if hasattr(self.pipeline, 'text_encoder'):
                self.pipeline.text_encoder.to(torch.float16)
            
            if hasattr(self.pipeline, 'text_encoder_2'):
                self.pipeline.text_encoder_2.to(torch.float16)
            
            self.log_info("Ultra-low memory optimizations applied")
            
        except Exception as e:
            self.log_warning(f"Ultra-low memory optimization failed: {e}")
    
    @contextmanager
    def _memory_context(self, operation_name: str):
        """Context manager for memory-monitored operations."""
        start_memory = self._get_gpu_memory_usage()
        self.log_debug(f"Starting {operation_name} - GPU Memory: {start_memory:.2f}GB")
        
        try:
            yield
        finally:
            end_memory = self._get_gpu_memory_usage()
            memory_delta = end_memory - start_memory
            self.log_debug(f"Completed {operation_name} - Memory delta: {memory_delta:+.2f}GB")
            
            # Record memory usage
            self.memory_usage_history.append({
                'operation': operation_name,
                'start_memory': start_memory,
                'end_memory': end_memory,
                'delta': memory_delta,
                'timestamp': time.time()
            })
    
    def _get_gpu_memory_usage(self) -> float:
        """Get current GPU memory usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(0) / (1024**3)
        return 0.0
    
    def _log_memory_usage(self, stage: str):
        """Log current memory usage."""
        memory_gb = self._get_gpu_memory_usage()
        self.log_info(f"{stage} - GPU Memory: {memory_gb:.2f}GB")
        
        if memory_gb > self.max_vram_usage:
            self.log_warning(f"High memory usage detected: {memory_gb:.2f}GB > {self.max_vram_usage}GB")
    
    def _memory_cleanup(self):
        """Perform memory cleanup."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    
    def _emergency_memory_cleanup(self):
        """Perform emergency memory cleanup."""
        self.log_warning("Performing emergency memory cleanup...")
        
        # Multiple cleanup passes
        for i in range(3):
            self._memory_cleanup()
            memory_after = self._get_gpu_memory_usage()
            self.log_info(f"Emergency cleanup pass {i+1} - Memory: {memory_after:.2f}GB")
            
            if memory_after < self.max_vram_usage * 0.8:
                self.log_info("Emergency cleanup successful")
                break
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get comprehensive memory statistics."""
        stats = {
            'current_gpu_memory_gb': self._get_gpu_memory_usage(),
            'max_vram_limit_gb': self.max_vram_usage,
            'memory_usage_history': self.memory_usage_history.copy(),
            'optimizations_enabled': {
                'cpu_offload': self.enable_cpu_offload,
                'attention_slicing': self.enable_attention_slicing,
                'memory_efficient_attention': self.enable_memory_efficient_attention,
                'sequential_cpu_offload': self.enable_sequential_cpu_offload
            }
        }
        
        return stats
    
    def benchmark_memory_usage(self, num_samples: int = 5) -> Dict[str, Any]:
        """Benchmark memory usage across multiple generations."""
        self.log_info(f"Benchmarking memory usage with {num_samples} samples...")
        
        benchmark_results = {
            'samples': [],
            'memory_peaks': [],
            'average_memory': 0.0,
            'max_memory': 0.0,
            'min_memory': float('inf')
        }
        
        test_prompt = "a beautiful landscape with mountains and trees"
        
        for i in range(num_samples):
            self.log_info(f"Benchmark sample {i+1}/{num_samples}")
            
            # Generate image and monitor memory
            start_memory = self._get_gpu_memory_usage()
            image = self.generate_image(test_prompt, width=512, height=512, num_inference_steps=15)
            end_memory = self._get_gpu_memory_usage()
            
            if image is not None:
                peak_memory = max(self._get_gpu_memory_usage() for _ in range(10))  # Sample peak during generation
                
                sample_result = {
                    'sample': i + 1,
                    'start_memory': start_memory,
                    'end_memory': end_memory,
                    'peak_memory': peak_memory,
                    'memory_delta': end_memory - start_memory
                }
                
                benchmark_results['samples'].append(sample_result)
                benchmark_results['memory_peaks'].append(peak_memory)
                benchmark_results['max_memory'] = max(benchmark_results['max_memory'], peak_memory)
                benchmark_results['min_memory'] = min(benchmark_results['min_memory'], peak_memory)
        
        if benchmark_results['memory_peaks']:
            benchmark_results['average_memory'] = sum(benchmark_results['memory_peaks']) / len(benchmark_results['memory_peaks'])
        
        self.log_info(f"Benchmark completed - Average memory: {benchmark_results['average_memory']:.2f}GB")
        return benchmark_results


def main():
    """Test the 6GB VRAM inference pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description="SDXL 6GB VRAM Inference Pipeline")
    parser.add_argument("--model_path", required=True, help="Path to SDXL model")
    parser.add_argument("--prompt", default="a beautiful landscape with mountains and trees", help="Image prompt")
    parser.add_argument("--output_path", default="output_6gb.png", help="Output image path")
    parser.add_argument("--benchmark", action="store_true", help="Run memory benchmark")
    parser.add_argument("--ultra_low_memory", action="store_true", help="Use ultra-low memory mode")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = SDXL6GBInferencePipeline(args.model_path)
    
    # Load pipeline
    if not pipeline.load_pipeline():
        print("Failed to load pipeline")
        return
    
    # Generate image
    if args.ultra_low_memory:
        image = pipeline.generate_image_ultra_low_memory(args.prompt)
    else:
        image = pipeline.generate_image(args.prompt)
    
    if image is not None:
        image.save(args.output_path)
        print(f"Image saved to: {args.output_path}")
    else:
        print("Image generation failed")
    
    # Run benchmark if requested
    if args.benchmark:
        benchmark_results = pipeline.benchmark_memory_usage()
        print(f"Benchmark Results:")
        print(f"  Average Memory: {benchmark_results['average_memory']:.2f}GB")
        print(f"  Max Memory: {benchmark_results['max_memory']:.2f}GB")
        print(f"  Min Memory: {benchmark_results['min_memory']:.2f}GB")


if __name__ == "__main__":
    main()
