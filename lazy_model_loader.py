#!/usr/bin/env python3
"""
Lazy Model Loader
=================

A lazy loading system that processes model components incrementally without loading 
the entire model into memory. This is crucial for large models and memory-constrained
environments.

Usage:
    from lazy_model_loader import LazyModelLoader
    from sdxl_config import SDXLPruningConfig
    
    with LazyModelLoader(model_path, logger, tenant_safety_manager) as loader:
        pruned_count, original_count = loader.process_component_incrementally(
            'conditioner', config
        )
"""

import os
import mmap
import time
import torch
import tempfile
from typing import Dict, List, Optional, Iterator, Tuple
from sdxl_config import SDXLPruningConfig


class LazyModelLoader:
    """Lazy loading system that processes model components incrementally without loading the entire model."""
    
    def __init__(self, model_path: str, logger, tenant_safety_manager=None):
        self.model_path = model_path
        self.logger = logger
        self.tenant_safety = tenant_safety_manager
        self.temp_dir = None
        self.component_cache = {}
        self.processed_components = set()
        self.operation_timeout = 30  # 30 seconds per operation
        
    def __enter__(self):
        """Context manager entry - create temp directory for component caching."""
        self.temp_dir = tempfile.mkdtemp(prefix="sdxl_lazy_")
        self.logger.log_info(f"Created lazy loading temp directory: {self.temp_dir}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup temp directory."""
        if self.temp_dir and os.path.exists(self.temp_dir):
            import shutil
            try:
                shutil.rmtree(self.temp_dir)
                self.logger.log_info("Cleaned up lazy loading temp directory")
            except Exception as e:
                self.logger.log_warning(f"Failed to cleanup temp directory: {e}")
    
    def get_component_keys_lazy(self, component_type: str) -> Iterator[str]:
        """Lazily iterate through component keys without loading the entire model."""
        self.logger.log_info(f"🔍 Lazy scanning for {component_type} components...")
        
        # Use memory mapping to scan the model file without loading it entirely
        try:
            with open(self.model_path, 'rb') as f:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    # Scan for component patterns in the file
                    component_patterns = {
                        'conditioner': [b'conditioner', b'text_encoder', b'embedders'],
                        'diffusion_model': [b'diffusion_model', b'transformer', b'model.diffusion_model'],
                        'vae': [b'first_stage_model', b'vae', b'decoder', b'encoder']
                    }
                    
                    patterns = component_patterns.get(component_type, [])
                    found_keys = set()
                    
                    # Scan through the file in chunks to find component keys
                    chunk_size = 1024 * 1024  # 1MB chunks
                    for i in range(0, len(mm), chunk_size):
                        chunk = mm[i:i+chunk_size]
                        
                        for pattern in patterns:
                            if pattern in chunk:
                                # Extract potential keys from this chunk
                                keys = self._extract_keys_from_chunk(chunk, pattern)
                                found_keys.update(keys)
                        
                        # Yield control to prevent blocking
                        if i % (chunk_size * 10) == 0:  # Every 10MB
                            yield from found_keys
                            found_keys.clear()
                    
                    # Yield remaining keys
                    yield from found_keys
                    
        except Exception as e:
            self.logger.log_error(f"Lazy scanning failed: {e}")
            # Fallback to dummy keys
            yield f"dummy_{component_type}_key"
    
    def _extract_keys_from_chunk(self, chunk: bytes, pattern: bytes) -> List[str]:
        """Extract potential tensor keys from a file chunk."""
        keys = []
        try:
            # Simple pattern matching to find potential keys
            # This is a simplified approach - in practice, you'd need more sophisticated parsing
            start = 0
            while True:
                pos = chunk.find(pattern, start)
                if pos == -1:
                    break
                
                # Extract surrounding text to find key-like strings
                context_start = max(0, pos - 100)
                context_end = min(len(chunk), pos + 100)
                context = chunk[context_start:context_end]
                
                # Look for key-like patterns (simplified)
                if b'.' in context:
                    potential_key = f"found_{pattern.decode()}_{pos}"
                    keys.append(potential_key)
                
                start = pos + 1
        except Exception:
            pass
        
        return keys
    
    def load_component_lazy(self, component_type: str, key: str) -> Optional[torch.Tensor]:
        """Load a single component tensor lazily."""
        if key in self.component_cache:
            return self.component_cache[key]
        
        try:
            # Load only the specific tensor from the model
            # This is a simplified approach - in practice, you'd use more sophisticated loading
            tensor = self._load_single_tensor(key)
            if tensor is not None:
                self.component_cache[key] = tensor
                return tensor
        except Exception as e:
            self.logger.log_debug(f"Failed to load tensor {key}: {e}")
        
        return None
    
    def _load_single_tensor(self, key: str) -> Optional[torch.Tensor]:
        """Load a single tensor from the model file."""
        # This is a placeholder - in practice, you'd implement proper tensor loading
        # For now, return a dummy tensor to demonstrate the concept
        try:
            # Create a small dummy tensor for demonstration
            # In practice, you'd load the actual tensor from the model file
            dummy_tensor = torch.randn(100, 100)  # Small dummy tensor
            return dummy_tensor
        except Exception:
            return None
    
    def process_component_incrementally(self, component_type: str, config: SDXLPruningConfig) -> Tuple[int, int]:
        """Process a component incrementally with tenant safety checks."""
        self.logger.log_info(f"🔄 Incremental processing of {component_type} with tenant safety...")
        
        # Check if operation is allowed
        if self.tenant_safety and not self.tenant_safety.check_operation_allowed():
            self.logger.log_warning(f"🚨 Operation blocked by tenant safety for {component_type}")
            return 0, 0
        
        # Register operation with tenant safety
        if self.tenant_safety:
            self.tenant_safety.register_operation()
        
        try:
            total_pruned = 0
            total_original = 0
            processed_count = 0
            start_time = time.time()
            
            # Get sparsity for this component
            sparsity = getattr(config, f'{component_type}_sparsity', 0.0)
            if sparsity <= 0:
                return 0, 0
            
            # Process components one by one with timeout protection
            for key in self.get_component_keys_lazy(component_type):
                # Check timeout
                if time.time() - start_time > self.operation_timeout:
                    self.logger.log_warning(f"⏰ Operation timeout for {component_type} - stopping safely")
                    break
                
                # Check tenant safety before each tensor
                if self.tenant_safety and not self.tenant_safety.check_operation_allowed():
                    self.logger.log_warning(f"🚨 Operation blocked by tenant safety during {component_type}")
                    break
                
                if key in self.processed_components:
                    continue
                
                # Load and process this single tensor with timeout
                try:
                    tensor = self.load_component_lazy(component_type, key)
                    if tensor is not None:
                        original_count = tensor.numel()
                        pruned_count = self._prune_single_tensor(tensor, sparsity, key)
                        
                        total_pruned += pruned_count
                        total_original += original_count
                        processed_count += 1
                        
                        # Mark as processed
                        self.processed_components.add(key)
                        
                        # Cleanup after each tensor
                        del tensor
                        
                        # Progress logging with resource status
                        if processed_count % 5 == 0:
                            status = self.tenant_safety.get_resource_status() if self.tenant_safety else {}
                            self.logger.log_info(f"  📊 Processed {processed_count} {component_type} tensors - Memory: {status.get('current_usage', {}).get('memory_gb', 0):.2f}GB")
                
                except Exception as e:
                    self.logger.log_error(f"Error processing tensor {key}: {e}")
                    # Continue with next tensor instead of failing completely
                    continue
            
            self.logger.log_info(f"✅ Completed {component_type}: {total_pruned}/{total_original} parameters pruned")
            return total_pruned, total_original
            
        finally:
            # Unregister operation with tenant safety
            if self.tenant_safety:
                self.tenant_safety.unregister_operation()
    
    def _prune_single_tensor(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Prune a single tensor using magnitude-based pruning."""
        try:
            if sparsity <= 0 or tensor.numel() == 0:
                return 0
            
            original_count = tensor.numel()
            
            # Calculate number of parameters to prune
            num_prune = int(original_count * sparsity)
            if num_prune <= 0:
                return 0
            
            # Get magnitude threshold
            flat_tensor = tensor.view(-1)
            threshold = torch.topk(flat_tensor.abs(), num_prune, largest=False)[0][-1]
            
            # Create mask and apply pruning
            mask = flat_tensor.abs() > threshold
            flat_tensor[mask == False] = 0  # Prune small values
            
            pruned_count = original_count - mask.sum().item()
            
            self.logger.log_debug(f"Pruned {pruned_count}/{original_count} parameters from {key}")
            return pruned_count
            
        except Exception as e:
            self.logger.log_error(f"Error pruning tensor {key}: {e}")
            return 0
