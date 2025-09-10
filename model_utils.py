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
    
    def __init__(self):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load_model(self, model_path: str, **kwargs) -> torch.nn.Module:
        """Load a model from the specified path."""
        self.log_info(f"Loading model from: {model_path}")
        
        try:
            # Check if path exists
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model path does not exist: {model_path}")
            
            # Try different loading methods
            model = self._try_load_model(model_path, **kwargs)
            
            if model is None:
                raise RuntimeError("Failed to load model with any method")
            
            # Move to appropriate device
            model = model.to(self.device)
            
            # Set to evaluation mode
            model.eval()
            
            self.log_info("Model loaded successfully")
            return model
            
        except Exception as e:
            self.log_error(f"Error loading model: {e}")
            raise
    
    def _try_load_model(self, model_path: str, **kwargs) -> Optional[torch.nn.Module]:
        """Try different methods to load the model."""
        # Method 1: Try loading as PyTorch model
        try:
            if os.path.isfile(model_path) and model_path.endswith('.pt'):
                model = torch.load(model_path, map_location=self.device)
                self.log_info("Loaded model using torch.load")
                return model
        except Exception as e:
            self.log_debug(f"torch.load failed: {e}")
        
        # Method 2: Try loading from directory with config
        try:
            if os.path.isdir(model_path):
                # Look for model files
                model_files = [f for f in os.listdir(model_path) 
                             if f.endswith(('.pt', '.pth', '.bin', '.safetensors'))]
                
                if model_files:
                    # Try loading the first model file
                    model_file = os.path.join(model_path, model_files[0])
                    model = torch.load(model_file, map_location=self.device)
                    self.log_info(f"Loaded model from directory: {model_file}")
                    return model
        except Exception as e:
            self.log_debug(f"Directory loading failed: {e}")
        
        # Method 3: Try loading with transformers library (if available)
        try:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(
                model_path,
                torch_dtype=kwargs.get('torch_dtype', torch.float32),
                local_files_only=kwargs.get('local_files_only', True),
                use_safetensors=kwargs.get('use_safetensors', True)
            )
            self.log_info("Loaded model using transformers library")
            return model
        except ImportError:
            self.log_debug("Transformers library not available")
        except Exception as e:
            self.log_debug(f"Transformers loading failed: {e}")
        
        return None
    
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
                   config: Optional[PruningConfig] = None, **kwargs) -> bool:
        """Save the model to the specified path."""
        self.log_info(f"Saving model to: {output_path}")
        
        try:
            # Create output directory
            os.makedirs(output_path, exist_ok=True)
            
            # Save the model
            self._save_model_files(model, output_path, **kwargs)
            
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
    
    def _save_model_files(self, model: torch.nn.Module, output_path: str, **kwargs):
        """Save model files using different methods."""
        # Method 1: Try saving with transformers library (if available)
        try:
            if hasattr(model, 'save_pretrained'):
                model.save_pretrained(
                    output_path,
                    torch_dtype=kwargs.get('torch_dtype', torch.float32),
                    use_safetensors=kwargs.get('use_safetensors', True)
                )
                self.log_info("Saved model using transformers library")
                return
        except Exception as e:
            self.log_debug(f"Transformers saving failed: {e}")
        
        # Method 2: Save as PyTorch model
        try:
            model_path = os.path.join(output_path, "model.pt")
            torch.save(model.state_dict(), model_path)
            self.log_info("Saved model using torch.save")
        except Exception as e:
            self.log_error(f"PyTorch saving failed: {e}")
            raise
    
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
            metadata['pruning_config'] = config.to_dict()
        
        metadata_path = os.path.join(output_path, "metadata.json")
        
        try:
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
