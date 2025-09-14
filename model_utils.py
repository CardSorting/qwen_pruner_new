"""
Model utilities for Qwen-Image pruning system.
Model loading, saving, and validation functionality.
"""

import torch
import torch.nn as nn
import os
import json
from typing import Dict, List, Optional, Any, Union
from datetime import datetime

from config import PruningConfig
from logger import LoggerMixin


class ModelLoader(LoggerMixin):
    """Model loading utilities."""
    
    def __init__(self, force_cpu: bool = False):
        super().__init__()
        if force_cpu or not torch.cuda.is_available():
            self.device = torch.device('cpu')
            self.log_info("Using CPU device")
        else:
            self.device = torch.device('cuda')
            self.log_info(f"Using CUDA device: {torch.cuda.get_device_name()}")
            self._check_gpu_memory()
    
    def _check_gpu_memory(self):
        """Check GPU memory availability and warn if low."""
        if torch.cuda.is_available():
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allocated_memory = torch.cuda.memory_allocated(0)
            cached_memory = torch.cuda.memory_reserved(0)
            free_memory = total_memory - allocated_memory
            
            total_gb = total_memory / (1024**3)
            allocated_gb = allocated_memory / (1024**3)
            free_gb = free_memory / (1024**3)
            
            self.log_info(f"GPU Memory: {allocated_gb:.2f}GB allocated, {free_gb:.2f}GB free, {total_gb:.2f}GB total")
            
            # Warn if less than 2GB free
            if free_gb < 2.0:
                self.log_warning(f"Low GPU memory: only {free_gb:.2f}GB free. Consider using --force_cpu or --use_dummy_model")
    
    def _move_to_device(self, model: torch.nn.Module) -> torch.nn.Module:
        """Move model to device with memory management."""
        # Clear GPU cache before moving model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Move model to device
        model = model.to(self.device)
        
        # Clear cache again after moving
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return model
    
    def _check_library(self, library_name: str) -> bool:
        """Check if a library is available."""
        try:
            if library_name == 'transformers':
                import transformers
                return True
            elif library_name == 'diffusers':
                import diffusers
                return True
            elif library_name == 'safetensors':
                import safetensors
                return True
            else:
                return False
        except ImportError:
            return False
    
    def load_model(self, model_path: str, **kwargs) -> torch.nn.Module:
        """Load a model from the specified path."""
        self.log_info(f"Loading model from: {model_path}")
        self.log_info(f"Device: {self.device}")
        
        try:
            # Check if path exists
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model path does not exist: {model_path}")
            
            # Log model path details for debugging
            if os.path.isdir(model_path):
                try:
                    contents = os.listdir(model_path)
                    self.log_info(f"Model directory contents: {contents}")
                except Exception as e:
                    self.log_warning(f"Could not list directory contents: {e}")
            else:
                self.log_info(f"Model file: {model_path}")
            
            # Try different loading methods
            model = self._try_load_model(model_path, **kwargs)
            
            if model is None:
                # Check if dummy model creation is requested
                if kwargs.get('use_dummy_model', False):
                    self.log_warning("All loading methods failed, creating dummy model for testing")
                    model = self._create_dummy_model()
                else:
                    # Provide more detailed error information
                    error_msg = f"Failed to load model with any method from: {model_path}"
                    if os.path.isdir(model_path):
                        try:
                            contents = os.listdir(model_path)
                            error_msg += f"\nDirectory contents: {contents}"
                        except:
                            pass
                    error_msg += f"\nDevice: {self.device}"
                    error_msg += f"\nAvailable libraries: transformers={self._check_library('transformers')}, diffusers={self._check_library('diffusers')}, safetensors={self._check_library('safetensors')}"
                    error_msg += f"\nTip: Use --use_dummy_model to create a dummy model for testing"
                    raise RuntimeError(error_msg)
            
            # Move to appropriate device with memory management
            try:
                model = self._move_to_device(model)
            except torch.cuda.OutOfMemoryError as e:
                self.log_error(f"CUDA out of memory: {e}")
                self.log_info("Attempting to load model on CPU instead...")
                self.device = torch.device('cpu')
                model = self._move_to_device(model)
                self.log_info("Model loaded on CPU due to GPU memory constraints")
            
            # Set to evaluation mode
            model.eval()
            
            self.log_info("Model loaded successfully")
            return model
            
        except Exception as e:
            self.log_error(f"Error loading model: {e}")
            raise
    
    def _try_load_model(self, model_path: str, **kwargs) -> Optional[torch.nn.Module]:
        """Try different methods to load the model."""
        self.log_debug(f"Attempting to load model from: {model_path}")
        self.log_debug(f"Device: {self.device}")
        self.log_debug(f"Available libraries: transformers={self._check_library('transformers')}, diffusers={self._check_library('diffusers')}, safetensors={self._check_library('safetensors')}")
        
        # Method 1: Try loading as PyTorch model
        try:
            if os.path.isfile(model_path) and model_path.endswith('.pt'):
                self.log_debug("Attempting torch.load for .pt file")
                model = torch.load(model_path, map_location=self.device, weights_only=True)
                self.log_info("Loaded model using torch.load")
                return model
            else:
                self.log_debug(f"Not a .pt file or not a file: {model_path}")
        except Exception as e:
            self.log_debug(f"torch.load failed: {e}")
        
        # Method 2: Try loading from directory with config
        try:
            if os.path.isdir(model_path):
                self.log_debug(f"Model path is a directory, exploring contents...")
                
                # List directory contents for debugging
                try:
                    contents = os.listdir(model_path)
                    self.log_debug(f"Directory contents: {contents}")
                except Exception as e:
                    self.log_debug(f"Could not list directory contents: {e}")
                
                # Look for model files
                model_files = [f for f in os.listdir(model_path) 
                             if f.endswith(('.pt', '.pth', '.bin', '.safetensors'))]
                
                self.log_debug(f"Found model files: {model_files}")
                
                if model_files:
                    # Try loading the first model file
                    model_file = os.path.join(model_path, model_files[0])
                    self.log_debug(f"Attempting to load: {model_file}")
                    model = torch.load(model_file, map_location=self.device, weights_only=True)
                    self.log_info(f"Loaded model from directory: {model_file}")
                    return model
                else:
                    self.log_debug("No model files found in directory")
        except Exception as e:
            self.log_debug(f"Directory loading failed: {e}")
        
        # Method 3: Try loading with transformers library (if available)
        try:
            from transformers import AutoModel, AutoConfig, AutoModelForCausalLM, AutoModelForVision2Seq
            self.log_debug("Attempting to load with transformers library...")
            self.log_debug("Transformers library is available")
            
            # First check if there's a config file
            config_path = os.path.join(model_path, "config.json")
            if os.path.exists(config_path):
                self.log_debug("Found config.json, loading with transformers")
                
                # Try different model classes for multimodal models
                model_classes = [AutoModel, AutoModelForCausalLM, AutoModelForVision2Seq]
                
                for model_class in model_classes:
                    try:
                        model = model_class.from_pretrained(
                            model_path,
                            torch_dtype=kwargs.get('torch_dtype', torch.float32),
                            local_files_only=kwargs.get('local_files_only', True),
                            use_safetensors=kwargs.get('use_safetensors', True)
                        )
                        self.log_info(f"Loaded model using {model_class.__name__}")
                        return model
                    except Exception as e:
                        self.log_debug(f"Failed to load with {model_class.__name__}: {e}")
                        continue
            else:
                self.log_debug("No config.json found, trying direct loading")
                # Try loading without config
                model_classes = [AutoModel, AutoModelForCausalLM, AutoModelForVision2Seq]
                
                for model_class in model_classes:
                    try:
                        model = model_class.from_pretrained(
                            model_path,
                            torch_dtype=kwargs.get('torch_dtype', torch.float32),
                            local_files_only=kwargs.get('local_files_only', True),
                            use_safetensors=kwargs.get('use_safetensors', True)
                        )
                        self.log_info(f"Loaded model using {model_class.__name__} (no config)")
                        return model
                    except Exception as e:
                        self.log_debug(f"Failed to load with {model_class.__name__}: {e}")
                        continue
        except ImportError as e:
            self.log_debug(f"Transformers library not available: {e}")
        except Exception as e:
            self.log_debug(f"Transformers loading failed: {e}")
        
        # Method 4: Try loading with diffusers library (for diffusion models)
        try:
            from diffusers import StableDiffusionPipeline, DiffusionPipeline
            self.log_debug("Attempting to load with diffusers library...")
            
            # Check if this is a diffusion model by looking for model_index.json
            model_index_path = os.path.join(model_path, "model_index.json")
            if os.path.exists(model_index_path):
                self.log_debug("Found model_index.json, this appears to be a diffusion model")
                
                # Try loading as a diffusion pipeline
                # Skip CPU device mapping for diffusers as it's not supported
                if self.device.type == 'cpu':
                    self.log_debug("Skipping diffusers loading - CPU not supported by diffusers")
                    self.log_debug("Continuing to other loading methods...")
                    # Don't return None here, continue to other methods
                    pass
                else:
                    pipeline = DiffusionPipeline.from_pretrained(
                        model_path,
                        torch_dtype=kwargs.get('torch_dtype', torch.float32),
                        local_files_only=kwargs.get('local_files_only', True),
                        use_safetensors=kwargs.get('use_safetensors', True)
                    )
                    
                    # For Qwen-Image, we want to work with the transformer component
                    if hasattr(pipeline, 'transformer'):
                        model = pipeline.transformer
                        self.log_info("Loaded Qwen-Image transformer using diffusers library")
                        return model
                    elif hasattr(pipeline, 'unet'):
                        model = pipeline.unet
                        self.log_info("Loaded UNet using diffusers library")
                        return model
                    else:
                        # Return the entire pipeline as a model
                        self.log_info("Loaded diffusion pipeline using diffusers library")
                        return pipeline
            else:
                self.log_debug("No model_index.json found, skipping diffusers loading")
        except ImportError as e:
            self.log_debug(f"Diffusers library not available: {e}")
        except Exception as e:
            self.log_debug(f"Diffusers loading failed: {e}")
        
        # Method 4.5: Try loading individual components from diffusion model (CPU-friendly)
        try:
            self.log_debug("Attempting to load individual components from diffusion model...")
            
            # Check for component directories
            component_dirs = ['transformer', 'text_encoder', 'vae', 'unet']
            for component_dir in component_dirs:
                component_path = os.path.join(model_path, component_dir)
                if os.path.exists(component_path):
                    self.log_debug(f"Found {component_dir} component directory")
                    
                    # Try loading the component with transformers (CPU-friendly)
                    try:
                        from transformers import AutoModel, AutoModelForCausalLM, AutoModelForVision2Seq
                        
                        # Try different model classes
                        model_classes = [AutoModel, AutoModelForCausalLM, AutoModelForVision2Seq]
                        
                        for model_class in model_classes:
                            try:
                                component_model = model_class.from_pretrained(
                                    component_path,
                                    torch_dtype=kwargs.get('torch_dtype', torch.float32),
                                    local_files_only=kwargs.get('local_files_only', True),
                                    trust_remote_code=True  # Qwen models often need this
                                )
                                self.log_info(f"Loaded {component_dir} component using {model_class.__name__}")
                                return component_model
                            except Exception as e:
                                self.log_debug(f"Failed to load {component_dir} with {model_class.__name__}: {e}")
                                continue
                                
                    except Exception as e:
                        self.log_debug(f"Failed to load {component_dir} with transformers: {e}")
                        continue
            
            self.log_debug("No individual components could be loaded")
        except Exception as e:
            self.log_debug(f"Individual component loading failed: {e}")
        
        # Method 4.6: Try loading the entire model directory with transformers (CPU-friendly) - PRIORITY
        try:
            from transformers import AutoModel, AutoModelForCausalLM, AutoModelForVision2Seq
            self.log_debug("Attempting to load entire model directory with transformers (PRIORITY)...")
            
            # Try different model classes
            model_classes = [AutoModel, AutoModelForCausalLM, AutoModelForVision2Seq]
            
            for model_class in model_classes:
                try:
                    model = model_class.from_pretrained(
                        model_path,
                        torch_dtype=kwargs.get('torch_dtype', torch.float32),
                        local_files_only=kwargs.get('local_files_only', True),
                        use_safetensors=kwargs.get('use_safetensors', True),
                        trust_remote_code=True  # Qwen models often need this
                    )
                    self.log_info(f"Loaded model using {model_class.__name__} with trust_remote_code")
                    return model
                except Exception as e:
                    self.log_debug(f"Failed to load with {model_class.__name__}: {e}")
                    continue
        except Exception as e:
            self.log_debug(f"Transformers directory loading failed: {e}")
        
        # Method 4.7: Try loading with safetensors directly (CPU-friendly) - FALLBACK
        try:
            from safetensors.torch import load_file
            self.log_debug("Attempting to load with safetensors directly...")
            
            # First try to load the main model directory with transformers
            # This should be tried before individual safetensors files
            try:
                from transformers import AutoModel, AutoModelForCausalLM, AutoModelForVision2Seq
                self.log_debug("Attempting to load main model directory with transformers first...")
                
                model_classes = [AutoModel, AutoModelForCausalLM, AutoModelForVision2Seq]
                
                for model_class in model_classes:
                    try:
                        model = model_class.from_pretrained(
                            model_path,
                            torch_dtype=kwargs.get('torch_dtype', torch.float32),
                            local_files_only=kwargs.get('local_files_only', True),
                            use_safetensors=kwargs.get('use_safetensors', True),
                            trust_remote_code=True  # Qwen models often need this
                        )
                        self.log_info(f"Loaded main model using {model_class.__name__} with trust_remote_code")
                        return model
                    except Exception as e:
                        self.log_debug(f"Failed to load main model with {model_class.__name__}: {e}")
                        continue
            except Exception as e:
                self.log_debug(f"Main model loading with transformers failed: {e}")
            
            # If main model loading fails, try individual safetensors files as fallback
            self.log_debug("Main model loading failed, trying individual safetensors files...")
            
            # Look for safetensors files in the model directory
            for root, dirs, files in os.walk(model_path):
                safetensors_files = [f for f in files if f.endswith('.safetensors')]
                if safetensors_files:
                    # Load the first safetensors file
                    safetensors_file = os.path.join(root, safetensors_files[0])
                    state_dict = load_file(safetensors_file)
                    
                    # Create a dummy model structure (this is a fallback)
                    class DummyQwenImageModel(nn.Module):
                        def __init__(self, state_dict):
                            super().__init__()
                            self._state_dict_data = state_dict
                            # Create parameters from state dict
                            for name, tensor in state_dict.items():
                                self.register_parameter(name.replace('.', '_'), nn.Parameter(tensor))
                    
                    model = DummyQwenImageModel(state_dict)
                    self.log_info(f"Loaded model using safetensors: {safetensors_file}")
                    return model
        except ImportError as e:
            self.log_debug(f"Safetensors library not available: {e}")
        except Exception as e:
            self.log_debug(f"Safetensors loading failed: {e}")
        
        # Method 4.8: Try loading SDXL models specifically
        try:
            self.log_debug("Attempting to load SDXL model...")
            
            # Check if this is an SDXL model by looking for specific files
            if os.path.isfile(model_path) and model_path.endswith('.safetensors'):
                # Try loading as SDXL checkpoint
                try:
                    from safetensors import safe_open
                    with safe_open(model_path, framework='pt', device='cpu') as f:
                        # Check if this looks like an SDXL model
                        keys = list(f.keys())
                        if any('conditioner.embedders' in key or 'model.diffusion_model' in key for key in keys):
                            self.log_debug("Detected SDXL model structure")
                            
                            # Create a wrapper model that preserves the original structure
                            class SDXLModelWrapper(nn.Module):
                                def __init__(self, state_dict):
                                    super().__init__()
                                    self._state_dict_data = state_dict
                                    # Register all parameters with their original names
                                    for name, tensor in state_dict.items():
                                        # Convert tensor names to valid parameter names
                                        param_name = name.replace('.', '_').replace('-', '_')
                                        self.register_parameter(param_name, nn.Parameter(tensor))
                                    
                                    # Store original state dict for saving
                                    self._original_state_dict = state_dict
                                
                                def state_dict(self):
                                    # Return the original state dict structure
                                    return self._original_state_dict
                                
                                def forward(self, *args, **kwargs):
                                    # This is a placeholder - the actual forward pass would be handled by diffusers
                                    return None
                            
                            # Load the state dict
                            state_dict = {}
                            for key in keys:
                                state_dict[key] = f.get_tensor(key)
                            
                            model = SDXLModelWrapper(state_dict)
                            self.log_info(f"Loaded SDXL model with {len(keys)} tensors")
                            return model
                            
                except Exception as e:
                    self.log_debug(f"SDXL loading failed: {e}")
            
        except Exception as e:
            self.log_debug(f"SDXL model detection failed: {e}")
        
        # Method 4.9: Try loading PyTorch model files directly (CPU-friendly)
        try:
            self.log_debug("Attempting to load PyTorch model files directly...")
            
            # Look for PyTorch model files
            for root, dirs, files in os.walk(model_path):
                pytorch_files = [f for f in files if f.endswith(('.pt', '.pth', '.bin'))]
                if pytorch_files:
                    # Load the first PyTorch file
                    pytorch_file = os.path.join(root, pytorch_files[0])
                    model = torch.load(pytorch_file, map_location='cpu', weights_only=True)  # Force CPU loading
                    self.log_info(f"Loaded model using torch.load: {pytorch_file}")
                    return model
        except Exception as e:
            self.log_debug(f"PyTorch direct loading failed: {e}")
        
        # Method 4.9: Create a dummy model for testing (fallback) - ONLY if explicitly requested
        if kwargs.get('use_dummy_model', False):
            try:
                self.log_debug("Creating dummy model for testing (explicitly requested)...")
                model = self._create_dummy_model()
                self.log_info("Created dummy model for testing")
                return model
            except Exception as e:
                self.log_debug(f"Dummy model creation failed: {e}")
        
        self.log_debug("All loading methods failed")
        self.log_debug("Attempted methods: torch.load, directory loading, transformers, diffusers, individual components, safetensors, PyTorch direct")
        if kwargs.get('use_dummy_model', False):
            self.log_debug("Dummy model creation was attempted but failed")
        return None
    
    def _create_dummy_model(self) -> torch.nn.Module:
        """Create a dummy model for testing when real model can't be loaded."""
        class DummyQwenImageModel(nn.Module):
            def __init__(self):
                super().__init__()
                # Create a simple model structure similar to Qwen-Image
                self.text_encoder = nn.Sequential(
                    nn.Linear(768, 1024),
                    nn.ReLU(),
                    nn.Linear(1024, 768)
                )
                
                self.transformer = nn.Sequential(
                    nn.Linear(768, 1024),
                    nn.ReLU(),
                    nn.Linear(1024, 768)
                )
                
                self.vae = nn.Sequential(
                    nn.Linear(768, 512),
                    nn.ReLU(),
                    nn.Linear(512, 768)
                )
                
                # Add some attention layers
                self.attention_layers = nn.ModuleList([
                    nn.MultiheadAttention(768, 8) for _ in range(12)
                ])
            
            def forward(self, x):
                return self.transformer(x)
        
        return DummyQwenImageModel()
    
    def validate_model(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Validate the loaded model."""
        self.log_info("Validating model...")
        
        validation_result = {
            'is_valid': True,
            'warnings': [],
            'errors': [],
            'model_info': {}
        }
        
        try:
            # Check if model has parameters
            total_params = sum(p.numel() for p in model.parameters())
            if total_params == 0:
                validation_result['errors'].append("Model has no parameters")
                validation_result['is_valid'] = False
            else:
                validation_result['model_info']['total_parameters'] = total_params
            
            # Check for NaN or infinite values
            for name, param in model.named_parameters():
                if torch.isnan(param).any():
                    validation_result['errors'].append(f"NaN values found in parameter: {name}")
                    validation_result['is_valid'] = False
                
                if torch.isinf(param).any():
                    validation_result['errors'].append(f"Infinite values found in parameter: {name}")
                    validation_result['is_valid'] = False
            
            # Check model components
            components_found = []
            for name, module in model.named_modules():
                if any(comp in name.lower() for comp in ['text_encoder', 'transformer', 'vae', 'unet']):
                    components_found.append(name)
            
            if not components_found:
                validation_result['warnings'].append("No expected components (text_encoder, transformer, vae) found")
            
            validation_result['model_info']['components_found'] = components_found
            
            # Check device
            validation_result['model_info']['device'] = str(next(model.parameters()).device)
            
            # Check data type
            param_dtypes = set(p.dtype for p in model.parameters())
            validation_result['model_info']['parameter_dtypes'] = list(param_dtypes)
            
            if len(param_dtypes) > 1:
                validation_result['warnings'].append("Model has mixed parameter data types")
            
        except Exception as e:
            validation_result['errors'].append(f"Validation error: {e}")
            validation_result['is_valid'] = False
        
        self.log_info(f"Model validation completed. Valid: {validation_result['is_valid']}")
        return validation_result


class ModelSaver(LoggerMixin):
    """Model saving utilities."""
    
    def __init__(self):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def save_model(self, model: torch.nn.Module, output_path: str, 
                   config: Optional[PruningConfig] = None, original_model_path: str = None, **kwargs) -> bool:
        """Save the model to the specified path."""
        self.log_info(f"Saving model to: {output_path}")
        self.log_info(f"Original model path: {original_model_path}")
        
        try:
            # Create output directory (ensure it's a directory, not a file)
            if not output_path.endswith('/'):
                output_path = output_path + '/'
            os.makedirs(output_path, exist_ok=True)
            
            # Save the model
            self._save_model_files(model, output_path, original_model_path=original_model_path, **kwargs)
            
            # Save configuration if provided
            if config is not None:
                self._save_config(config, output_path)
            
            # Save metadata
            self._save_metadata(model, output_path, config)
            
            self.log_info("Model saved successfully")
            return True
            
        except Exception as e:
            self.log_error(f"Error saving model: {e}")
            return False
    
    def _save_model_files(self, model: torch.nn.Module, output_path: str, original_model_path: str = None, **kwargs):
        """Save model files using different methods."""
        self.log_debug(f"Model type: {type(model).__name__}")
        self.log_debug(f"Model has save_pretrained: {hasattr(model, 'save_pretrained')}")
        
        # Validate model before saving
        try:
            # Check if model has any problematic attributes
            for name, attr in model.__dict__.items():
                if isinstance(attr, dict) and callable(attr):
                    self.log_warning(f"Model has callable dict attribute: {name}")
        except Exception as e:
            self.log_debug(f"Model validation warning: {e}")
        
        # Method 1: Try saving with transformers library (if available)
        try:
            if hasattr(model, 'save_pretrained') and callable(getattr(model, 'save_pretrained')):
                self.log_debug("Attempting to save with transformers library")
                model.save_pretrained(
                    output_path,
                    torch_dtype=kwargs.get('torch_dtype', torch.float32),
                    use_safetensors=kwargs.get('use_safetensors', True)
                )
                self.log_info("Saved model using transformers library")
                return
        except Exception as e:
            self.log_debug(f"Transformers saving failed: {e}")
            # Check if the error is related to dict being callable
            if "'dict' object is not callable" in str(e):
                self.log_warning("Model has problematic dict attributes, skipping transformers save method")
        
        # Method 2: Save as PyTorch model
        try:
            # Use original model filename if available, otherwise use default
            if original_model_path:
                original_filename = os.path.basename(original_model_path)
                # Keep the original extension or default to .safetensors
                if original_filename.endswith('.safetensors'):
                    model_filename = original_filename
                elif original_filename.endswith(('.pt', '.pth', '.bin')):
                    model_filename = original_filename.replace('.pt', '.safetensors').replace('.pth', '.safetensors').replace('.bin', '.safetensors')
                else:
                    model_filename = original_filename + '.safetensors'
            else:
                model_filename = "model.safetensors"
            
            model_path = os.path.join(output_path, model_filename)
            self.log_debug(f"Saving model to: {model_path}")
            
            # Ensure model is in eval mode and get state dict
            model.eval()
            self.log_debug("Model set to eval mode")
            
            # Get state dict safely
            try:
                # Check if this is an SDXL model wrapper
                if hasattr(model, '_original_state_dict'):
                    self.log_debug("Using original SDXL state dict structure")
                    state_dict = model._original_state_dict
                else:
                    state_dict = model.state_dict()
                self.log_debug(f"State dict type: {type(state_dict)}")
                self.log_debug(f"State dict keys count: {len(state_dict)}")
            except Exception as e:
                self.log_warning(f"Could not get state_dict: {e}")
                # Try to get parameters directly
                state_dict = {}
                for name, param in model.named_parameters():
                    state_dict[name] = param.data
                self.log_debug(f"Created state dict from parameters: {len(state_dict)} keys")
            
            # Try to save as safetensors first, fallback to torch.save
            try:
                import safetensors.torch
                # Ensure we're saving as .safetensors
                if not model_path.endswith('.safetensors'):
                    if model_path.endswith('.pt'):
                        model_path = model_path.replace('.pt', '.safetensors')
                    else:
                        model_path = model_path + '.safetensors'
                
                safetensors.torch.save_file(state_dict, model_path)
                self.log_info("Saved model using safetensors")
            except ImportError:
                self.log_warning("safetensors not available, falling back to torch.save")
                # Change back to .pt for torch.save
                if model_path.endswith('.safetensors'):
                    model_path = model_path.replace('.safetensors', '.pt')
                torch.save(state_dict, model_path)
                self.log_info("Saved model using torch.save")
            except Exception as e:
                self.log_warning(f"safetensors saving failed: {e}, falling back to torch.save")
                # Change back to .pt for torch.save
                if model_path.endswith('.safetensors'):
                    model_path = model_path.replace('.safetensors', '.pt')
                torch.save(state_dict, model_path)
                self.log_info("Saved model using torch.save")
        except Exception as e:
            self.log_error(f"PyTorch saving failed: {e}")
            self.log_debug(f"Error type: {type(e)}")
            self.log_debug(f"Error args: {e.args}")
            
            # Try alternative saving method
            try:
                self.log_debug("Attempting alternative saving method")
                # Try saving the entire model instead of just state_dict
                torch.save(model, model_path)
                self.log_info("Saved model using alternative torch.save method")
            except Exception as e2:
                self.log_error(f"Alternative saving also failed: {e2}")
                raise e  # Raise the original error
    
    def _save_config(self, config: PruningConfig, output_path: str):
        """Save pruning configuration."""
        config_path = os.path.join(output_path, "pruning_config.json")
        
        try:
            with open(config_path, 'w') as f:
                json.dump(config.to_dict(), f, indent=2)
            self.log_info("Saved pruning configuration")
        except Exception as e:
            self.log_warning(f"Failed to save configuration: {e}")
    
    def _save_metadata(self, model: torch.nn.Module, output_path: str, 
                      config: Optional[PruningConfig] = None):
        """Save model metadata."""
        metadata = {
            'pruning_applied': config is not None,
            'timestamp': datetime.now().isoformat(),
            'model_info': {
                'total_parameters': sum(p.numel() for p in model.parameters()),
                'device': str(next(model.parameters()).device),
                'parameter_dtypes': list(set(p.dtype for p in model.parameters()))
            }
        }
        
        if config is not None:
            # Handle both PruningConfig objects and dictionaries
            if hasattr(config, 'to_dict'):
                metadata['pruning_config'] = config.to_dict()
            elif isinstance(config, dict):
                metadata['pruning_config'] = config
            else:
                self.log_warning(f"Unknown config type in metadata: {type(config)}")
                metadata['pruning_config'] = str(config)
        
        metadata_path = os.path.join(output_path, "metadata.json")
        
        try:
            # Convert torch dtypes to strings for JSON serialization
            def convert_dtypes(obj):
                if isinstance(obj, torch.dtype):
                    return str(obj)
                elif isinstance(obj, dict):
                    return {k: convert_dtypes(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_dtypes(item) for item in obj]
                else:
                    return obj
            
            metadata = convert_dtypes(metadata)
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            self.log_info("Saved model metadata")
        except Exception as e:
            self.log_warning(f"Failed to save metadata: {e}")
    
    def get_model_info(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Get information about the model."""
        info = {
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'device': str(next(model.parameters()).device),
            'parameter_dtypes': list(set(p.dtype for p in model.parameters())),
            'model_type': type(model).__name__,
            'components': []
        }
        
        # Find model components
        for name, module in model.named_modules():
            if any(comp in name.lower() for comp in ['text_encoder', 'transformer', 'vae', 'unet']):
                component_info = {
                    'name': name,
                    'type': type(module).__name__,
                    'parameters': sum(p.numel() for p in module.parameters())
                }
                info['components'].append(component_info)
        
        return info
