"""
Model analysis functionality for Qwen-Image pruning system.
Consolidated model analysis in one place.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import time
import gc
from collections import defaultdict

from pruning_types import ModelAnalysis, LayerInfo, AttentionHeadInfo
from logger import LoggerMixin


class ModelAnalyzer(LoggerMixin):
    """Comprehensive model analyzer for Qwen-Image models."""
    
    def __init__(self):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.analysis_cache = {}
    
    def analyze(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> ModelAnalysis:
        """Perform comprehensive model analysis."""
        self.log_info("Starting comprehensive model analysis...")
        
        # Get model components
        text_encoder_info = self._analyze_text_encoder(model)
        transformer_info = self._analyze_transformer(model)
        vae_info = self._analyze_vae(model)
        
        # Compute overall metrics
        total_parameters = sum(p.numel() for p in model.parameters())
        memory_usage = self._estimate_memory_usage(model)
        
        # Analyze attention patterns
        attention_patterns = self._analyze_attention_patterns(model)
        
        # Compute layer importance
        layer_importance = self._compute_layer_importance(model)
        
        # Generate pruning recommendations
        recommendations = self._generate_pruning_recommendations(
            text_encoder_info, transformer_info, vae_info, layer_importance
        )
        
        analysis = ModelAnalysis(
            text_encoder=text_encoder_info,
            transformer=transformer_info,
            vae=vae_info,
            total_parameters=total_parameters,
            memory_usage=memory_usage,
            attention_patterns=attention_patterns,
            layer_importance=layer_importance,
            recommended_layers_to_remove=recommendations['layers'],
            recommended_heads_to_remove=recommendations['heads'],
            recommended_sparsity=recommendations['sparsity']
        )
        
        self.log_info("Model analysis completed successfully")
        return analysis
    
    def _analyze_text_encoder_from_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Analyze text encoder from state dict for safetensors-based models."""
        # Look for conditioner/text encoder components
        text_encoder_keys = [k for k in state_dict.keys() if 'conditioner' in k or 'text_encoder' in k or 'text_model' in k]
        
        if not text_encoder_keys:
            return self._get_basic_model_info_from_state_dict(state_dict, 'text_encoder')
        
        # Count parameters
        num_parameters = sum(state_dict[k].numel() for k in text_encoder_keys)
        
        # Estimate layers from key patterns
        layer_keys = [k for k in text_encoder_keys if 'layers' in k and 'encoder' in k]
        unique_layers = set()
        for key in layer_keys:
            # Extract layer number from key like "encoder.layers.0"
            parts = key.split('.')
            for i, part in enumerate(parts):
                if part == 'layers' and i + 1 < len(parts) and parts[i + 1].isdigit():
                    unique_layers.add(int(parts[i + 1]))
        num_layers = len(unique_layers) if unique_layers else 0
        
        # Estimate hidden size from embedding weights
        hidden_size = 768  # Default
        for key in text_encoder_keys:
            if 'embedding.weight' in key and 'token' in key:
                tensor = state_dict[key]
                if len(tensor.shape) == 2:
                    hidden_size = tensor.shape[1]
                    break
        
        # Estimate attention heads (default to 12)
        num_attention_heads = 12
        
        return {
            'found': True,
            'num_layers': num_layers,
            'hidden_size': hidden_size,
            'num_attention_heads': num_attention_heads,
            'num_parameters': num_parameters,
            'component_type': 'conditioner/text_encoder',
            'analysis_method': 'state_dict',
            'sdxl_optimized': True,
            'pruning_recommendation': 'conservative' if num_layers < 8 else 'moderate'
        }
    
    def _analyze_transformer_from_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Analyze transformer from state dict for safetensors-based models."""
        # Look for model/transformer components
        transformer_keys = [k for k in state_dict.keys() if 'model.diffusion_model' in k or 'transformer' in k]
        
        if not transformer_keys:
            return self._get_basic_model_info_from_state_dict(state_dict, 'transformer')
        
        # Count parameters
        num_parameters = sum(state_dict[k].numel() for k in transformer_keys)
        
        # Estimate layers from key patterns - count unique transformer blocks
        layer_keys = [k for k in transformer_keys if 'transformer_blocks' in k]
        unique_layers = set()
        for key in layer_keys:
            # Extract layer number from key like "transformer_blocks_0"
            parts = key.split('.')
            for part in parts:
                if 'transformer_blocks_' in part:
                    try:
                        layer_num = int(part.split('_')[-1])
                        unique_layers.add(layer_num)
                    except:
                        pass
        
        # If no transformer blocks found, try counting input/output blocks
        if not unique_layers:
            input_blocks = [k for k in transformer_keys if 'input_blocks' in k]
            output_blocks = [k for k in transformer_keys if 'output_blocks' in k]
            if input_blocks or output_blocks:
                # Count unique block numbers
                for key in input_blocks + output_blocks:
                    parts = key.split('.')
                    for part in parts:
                        if 'blocks_' in part:
                            try:
                                block_num = int(part.split('_')[-1])
                                unique_layers.add(block_num)
                            except:
                                pass
        
        num_layers = len(unique_layers) if unique_layers else max(1, len(transformer_keys) // 100)  # Rough estimate
        
        # Estimate attention heads (default to 8 for SDXL)
        num_attention_heads = 8
        head_dim = 64  # Default
        
        return {
            'found': True,
            'num_layers': num_layers,
            'num_attention_heads': num_attention_heads,
            'head_dimension': head_dim,
            'num_parameters': num_parameters,
            'component_type': 'model/transformer',
            'analysis_method': 'state_dict',
            'sdxl_optimized': True,
            'pruning_recommendation': 'conservative' if num_layers < 20 else 'moderate'
        }
    
    def _analyze_vae_from_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Analyze VAE from state dict for safetensors-based models."""
        # Look for VAE components
        vae_keys = [k for k in state_dict.keys() if 'first_stage_model' in k or 'vae' in k]
        
        if not vae_keys:
            return self._get_basic_model_info_from_state_dict(state_dict, 'vae')
        
        # Count parameters
        num_parameters = sum(state_dict[k].numel() for k in vae_keys)
        
        # Estimate latent dimension (default to 4 for SDXL)
        latent_dim = 4
        
        return {
            'found': True,
            'num_parameters': num_parameters,
            'latent_dimension': latent_dim,
            'component_type': 'first_stage_model/vae',
            'analysis_method': 'state_dict',
            'sdxl_optimized': True,
            'pruning_recommendation': 'very_conservative'  # VAE should be pruned very conservatively
        }
    
    def _get_basic_model_info_from_state_dict(self, state_dict: Dict[str, torch.Tensor], component_type: str) -> Dict[str, Any]:
        """Get basic model info from state dict when component not found."""
        total_params = sum(tensor.numel() for tensor in state_dict.values())
        estimated_params = total_params // 10  # Rough estimate
        
        return {
            'found': False,
            'num_layers': 0,
            'num_parameters': estimated_params,
            'component_type': component_type,
            'analysis_method': 'state_dict_estimate',
            'note': f'Component not found, estimated from total model size'
        }
    
    def _analyze_text_encoder(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Analyze text encoder component."""
        self.log_debug("Analyzing text encoder...")
        self.log_debug(f"Model type: {type(model).__name__}")
        
        # Check if this is a safetensors-based model (DummyQwenImageModel)
        if hasattr(model, '_state_dict_data'):
            self.log_debug("Detected safetensors-based model, analyzing state dict directly")
            return self._analyze_text_encoder_from_state_dict(model._state_dict_data)
        
        # Find text encoder in model (Qwen2_5_VL uses language_model, SDXL uses conditioner)
        text_encoder = self._find_component(model, ['text_encoder', 'text_model', 'encoder', 'language_model', 'conditioner'])
        self.log_debug(f"Text encoder found: {text_encoder is not None}")
        if text_encoder is not None:
            self.log_debug(f"Text encoder type: {type(text_encoder).__name__}")
        
        if text_encoder is None:
            self.log_warning("Text encoder not found in model")
            # Debug: show what components are available
            self.log_debug("Available model components:")
            for name, module in model.named_modules():
                if len(name.split('.')) <= 3:  # Show top-level and second-level modules
                    self.log_debug(f"  {name}: {type(module).__name__}")
            # Try to get basic info from the overall model
            return self._get_basic_model_info(model, 'text_encoder')
        
        # Analyze structure
        layers = list(text_encoder.children())
        num_layers = len(layers)
        
        # Get configuration if available
        config = getattr(text_encoder, 'config', None)
        hidden_size = getattr(config, 'hidden_size', 768) if config else 768
        num_attention_heads = getattr(config, 'num_attention_heads', 12) if config else 12
        
        # Count parameters
        num_parameters = sum(p.numel() for p in text_encoder.parameters())
        
        return {
            'found': True,
            'num_layers': num_layers,
            'hidden_size': hidden_size,
            'num_attention_heads': num_attention_heads,
            'num_parameters': num_parameters,
            'layer_types': [type(layer).__name__ for layer in layers[:5]]  # First 5 layers
        }
    
    def _analyze_transformer(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Analyze transformer component."""
        self.log_debug("Analyzing transformer...")
        
        # Check if this is a safetensors-based model (DummyQwenImageModel)
        if hasattr(model, '_state_dict_data'):
            self.log_debug("Detected safetensors-based model, analyzing state dict directly")
            return self._analyze_transformer_from_state_dict(model._state_dict_data)
        
        # Find transformer in model (Qwen2_5_VL uses visual, SDXL uses model)
        transformer = self._find_component(model, ['transformer', 'unet', 'diffusion_model', 'visual', 'model'])
        self.log_debug(f"Transformer found: {transformer is not None}")
        if transformer is not None:
            self.log_debug(f"Transformer type: {type(transformer).__name__}")
        
        if transformer is None:
            self.log_warning("Transformer not found in model")
            # Debug: show what components are available
            self.log_debug("Available model components:")
            for name, module in model.named_modules():
                if len(name.split('.')) <= 3:  # Show top-level and second-level modules
                    self.log_debug(f"  {name}: {type(module).__name__}")
            return self._get_basic_model_info(model, 'transformer')
        
        # Analyze structure
        layers = list(transformer.children())
        num_layers = len(layers)
        
        # Get configuration if available
        config = getattr(transformer, 'config', None)
        num_attention_heads = getattr(config, 'num_attention_heads', 8) if config else 8
        attention_head_dim = getattr(config, 'attention_head_dim', 64) if config else 64
        
        # Count parameters
        num_parameters = sum(p.numel() for p in transformer.parameters())
        
        return {
            'found': True,
            'num_layers': num_layers,
            'num_attention_heads': num_attention_heads,
            'attention_head_dim': attention_head_dim,
            'num_parameters': num_parameters,
            'layer_types': [type(layer).__name__ for layer in layers[:5]]  # First 5 layers
        }
    
    def _analyze_vae(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Analyze VAE component."""
        self.log_debug("Analyzing VAE...")
        
        # Check if this is a safetensors-based model (DummyQwenImageModel)
        if hasattr(model, '_state_dict_data'):
            self.log_debug("Detected safetensors-based model, analyzing state dict directly")
            return self._analyze_vae_from_state_dict(model._state_dict_data)
        
        # Find VAE in model (SDXL uses first_stage_model)
        vae = self._find_component(model, ['vae', 'autoencoder', 'first_stage_model'])
        self.log_debug(f"VAE found: {vae is not None}")
        if vae is not None:
            self.log_debug(f"VAE type: {type(vae).__name__}")
        
        if vae is None:
            self.log_warning("VAE not found in model")
            return self._get_basic_model_info(model, 'vae')
        
        # Analyze structure
        num_parameters = sum(p.numel() for p in vae.parameters())
        
        # Get configuration if available
        config = getattr(vae, 'config', None)
        latent_dim = getattr(config, 'latent_dim', 4) if config else 4
        
        return {
            'found': True,
            'num_parameters': num_parameters,
            'latent_dim': latent_dim,
            'config_available': config is not None
        }
    
    def _find_component(self, model: torch.nn.Module, possible_names: List[str]) -> Optional[torch.nn.Module]:
        """Find a component in the model by name - OPTIMIZED VERSION."""
        # OPTIMIZATION: Cache component discovery to avoid repeated searches
        cache_key = f"{type(model).__name__}_{hash(tuple(possible_names))}"
        if hasattr(self, '_component_cache') and cache_key in self._component_cache:
            return self._component_cache[cache_key]
        
        if not hasattr(self, '_component_cache'):
            self._component_cache = {}
        
        # First, try direct attribute access (for diffusion models) - FASTEST
        for name in possible_names:
            if hasattr(model, name):
                component = getattr(model, name)
                self.log_debug(f"Found component '{name}' as direct attribute")
                self._component_cache[cache_key] = component
                return component
        
        # OPTIMIZATION: Limit named_modules search to prevent excessive iteration
        module_count = 0
        max_modules_to_check = 50  # Limit to prevent slowdown on huge models
        
        for name, module in model.named_modules():
            module_count += 1
            if module_count > max_modules_to_check:
                self.log_debug(f"Limited component search to {max_modules_to_check} modules for performance")
                break
                
            if any(possible_name in name.lower() for possible_name in possible_names):
                self.log_debug(f"Found component '{name}' in named_modules")
                self._component_cache[cache_key] = module
                return module
        
        # For diffusion models, try to find components in the pipeline
        if hasattr(model, 'components'):
            for name in possible_names:
                if name in model.components:
                    component = model.components[name]
                    self.log_debug(f"Found component '{name}' in pipeline components")
                    return component
        
        # Try to find by class name patterns
        for name, module in model.named_modules():
            module_class = type(module).__name__.lower()
            if any(possible_name in module_class for possible_name in possible_names):
                self.log_debug(f"Found component by class name '{module_class}'")
                return module
        
        # Special handling for Qwen-Image models
        model_class_name = type(model).__name__.lower()
        self.log_debug(f"Model class name: {model_class_name}")
        self.log_debug(f"Looking for components: {possible_names}")
        
        if 'qwen' in model_class_name and ('image' in model_class_name or 'transformer' in model_class_name):
            self.log_debug(f"Detected Qwen-Image model for component detection")
            
            # For text_encoder, look for text-related components
            if 'text_encoder' in possible_names:
                self.log_debug("Looking for text-related components in Qwen-Image model")
                for name, module in model.named_modules():
                    if any(name_part in name.lower() for name_part in ['txt_', 'text_', 'language_', 'time_text_']):
                        self.log_debug(f"Found Qwen-Image text component: {name}")
                        return module
                # If no specific text component, return main model
                self.log_debug("No specific text component found, using main model for text processing")
                return model
            
            # For transformer, the main model IS the transformer
            if any(name in possible_names for name in ['transformer', 'unet', 'diffusion_model']):
                self.log_debug("Using main model as transformer for Qwen-Image")
                return model
        
        # Legacy Qwen-Image handling
        if hasattr(model, 'language_model') and 'text_encoder' in possible_names:
            self.log_debug(f"Found Qwen-Image language_model for text_encoder")
            return getattr(model, 'language_model')
        
        if hasattr(model, 'visual') and 'transformer' in possible_names:
            self.log_debug(f"Found Qwen-Image visual for transformer")
            return getattr(model, 'visual')
        
        # Check if this is a diffusion pipeline with separate components
        if hasattr(model, 'components'):
            self.log_debug(f"Checking pipeline components for {possible_names}")
            for name in possible_names:
                if name in model.components:
                    component = model.components[name]
                    self.log_debug(f"Found component '{name}' in pipeline components")
                    return component
        
        # Try to find components in model attributes
        for attr_name in dir(model):
            if not attr_name.startswith('_') and hasattr(model, attr_name):
                attr_value = getattr(model, attr_name)
                if hasattr(attr_value, 'parameters'):
                    for name in possible_names:
                        if name in attr_name.lower():
                            self.log_debug(f"Found component '{attr_name}' for {name}")
                            return attr_value
        
        self.log_debug(f"No component found for: {possible_names}")
        return None
    
    def _get_basic_model_info(self, model: torch.nn.Module, component_type: str) -> Dict[str, Any]:
        """Get basic model information when specific components aren't found."""
        self.log_debug(f"Getting basic model info for {component_type}")
        
        # Show model structure for debugging
        self.log_debug("Model structure:")
        for name, module in model.named_modules():
            if len(name.split('.')) <= 2:  # Only show top-level modules
                self.log_debug(f"  {name}: {type(module).__name__}")
        
        # Get basic info from the overall model
        total_params = sum(p.numel() for p in model.parameters())
        num_modules = len(list(model.modules()))
        
        # Estimate component info based on model type
        if component_type == 'text_encoder':
            return {
                'found': False,
                'num_layers': num_modules // 4,  # Rough estimate
                'hidden_size': 768,  # Common default
                'num_attention_heads': 12,  # Common default
                'estimated': True
            }
        elif component_type == 'transformer':
            return {
                'found': False,
                'num_layers': num_modules // 3,  # Rough estimate
                'num_attention_heads': 8,  # Common default
                'attention_head_dim': 64,  # Common default
                'estimated': True
            }
        elif component_type == 'vae':
            return {
                'found': False,
                'num_parameters': total_params // 10,  # Rough estimate
                'latent_dim': 4,  # Common default
                'estimated': True
            }
        
        return {'found': False, 'estimated': True}
    
    def _estimate_memory_usage(self, model: torch.nn.Module) -> Dict[str, float]:
        """Estimate memory usage for different components."""
        memory_usage = {}
        
        # Total model memory (using actual dtype)
        total_params = sum(p.numel() for p in model.parameters())
        total_memory = self._estimate_memory_from_dtype(model, total_params)
        memory_usage['total'] = total_memory
        
        # Component-wise memory estimation
        text_encoder = self._find_component(model, ['text_encoder', 'text_model', 'encoder'])
        if text_encoder:
            text_params = sum(p.numel() for p in text_encoder.parameters())
            memory_usage['text_encoder'] = self._estimate_memory_from_dtype(text_encoder, text_params)
        
        transformer = self._find_component(model, ['transformer', 'unet', 'diffusion_model'])
        if transformer:
            transformer_params = sum(p.numel() for p in transformer.parameters())
            memory_usage['transformer'] = self._estimate_memory_from_dtype(transformer, transformer_params)
        
        vae = self._find_component(model, ['vae', 'autoencoder'])
        if vae:
            vae_params = sum(p.numel() for p in vae.parameters())
            memory_usage['vae'] = self._estimate_memory_from_dtype(vae, vae_params)
        
        return memory_usage
    
    def _estimate_memory_from_dtype(self, model: torch.nn.Module, param_count: int) -> float:
        """Estimate memory usage based on actual model parameter dtypes."""
        try:
            # Get the most common dtype from model parameters
            dtypes = [p.dtype for p in model.parameters()]
            if not dtypes:
                return 0.0
            
            # Use the most common dtype
            from collections import Counter
            dtype_counts = Counter(dtypes)
            most_common_dtype = dtype_counts.most_common(1)[0][0]
            
            # Calculate bytes per parameter based on dtype
            if most_common_dtype == torch.float32:
                bytes_per_param = 4
            elif most_common_dtype == torch.float16:
                bytes_per_param = 2
            elif most_common_dtype == torch.bfloat16:
                bytes_per_param = 2
            elif most_common_dtype == torch.int8:
                bytes_per_param = 1
            else:
                bytes_per_param = 4  # Default to float32
            
            memory_gb = (param_count * bytes_per_param) / (1024**3)
            return memory_gb
            
        except Exception as e:
            self.log_debug(f"Error estimating memory from dtype: {e}")
            # Fallback to float32 assumption
            return (param_count * 4) / (1024**3)
    
    def _analyze_attention_patterns(self, model: torch.nn.Module) -> Dict[str, List[float]]:
        """Analyze attention patterns in the model."""
        self.log_debug("Analyzing attention patterns...")
        
        patterns = {}
        
        # This is a simplified analysis - in practice, you'd need to run inference
        # and capture attention weights
        for name, module in model.named_modules():
            if 'attention' in name.lower() or 'attn' in name.lower():
                # Analyze attention pattern based on parameter distribution
                attention_params = list(module.parameters())
                if attention_params:
                    # Use parameter statistics as proxy for attention patterns
                    param_stats = []
                    for param in attention_params:
                        if param.numel() > 0:
                            param_stats.extend([
                                param.mean().item(),
                                param.std().item(),
                                param.min().item(),
                                param.max().item()
                            ])
                    patterns[name] = param_stats[:4] if param_stats else [0.1, 0.2, 0.3, 0.4]
                else:
                    patterns[name] = [0.1, 0.2, 0.3, 0.4]
        
        return patterns
    
    def _compute_layer_importance(self, model: torch.nn.Module) -> Dict[str, List[float]]:
        """Compute importance scores for layers."""
        self.log_debug("Computing layer importance...")
        
        importance = {}
        
        # Analyze text encoder layers
        text_encoder = self._find_component(model, ['text_encoder', 'text_model', 'encoder'])
        if text_encoder:
            text_layers = list(text_encoder.children())
            text_importance = []
            for i, layer in enumerate(text_layers):
                # Simple importance based on parameter count and layer position
                param_count = sum(p.numel() for p in layer.parameters())
                position_factor = 1.0 - (i / len(text_layers)) * 0.3  # Earlier layers slightly more important
                importance_score = param_count * position_factor
                text_importance.append(importance_score)
            
            # Normalize
            max_importance = max(text_importance) if text_importance else 1.0
            text_importance = [score / max_importance for score in text_importance]
            importance['text_encoder'] = text_importance
        
        # Analyze transformer layers
        transformer = self._find_component(model, ['transformer', 'unet', 'diffusion_model'])
        if transformer:
            transformer_layers = list(transformer.children())
            transformer_importance = []
            for i, layer in enumerate(transformer_layers):
                param_count = sum(p.numel() for p in layer.parameters())
                position_factor = 1.0 - (i / len(transformer_layers)) * 0.2
                importance_score = param_count * position_factor
                transformer_importance.append(importance_score)
            
            # Normalize
            max_importance = max(transformer_importance) if transformer_importance else 1.0
            transformer_importance = [score / max_importance for score in transformer_importance]
            importance['transformer'] = transformer_importance
        
        return importance
    
    def _generate_pruning_recommendations(self, text_encoder_info: Dict, transformer_info: Dict, 
                                        vae_info: Dict, layer_importance: Dict) -> Dict[str, Any]:
        """Generate pruning recommendations based on analysis."""
        recommendations = {
            'layers': {},
            'heads': {},
            'sparsity': {}
        }
        
        # Text encoder recommendations
        if text_encoder_info.get('found', False):
            num_layers = text_encoder_info['num_layers']
            importance_scores = layer_importance.get('text_encoder', [])
            
            # Recommend removing least important layers
            if importance_scores:
                # Sort layers by importance (ascending)
                layer_importance_pairs = list(enumerate(importance_scores))
                layer_importance_pairs.sort(key=lambda x: x[1])
                
                # Recommend removing bottom 20% of layers
                num_to_remove = max(1, int(num_layers * 0.2))
                recommended_layers = [idx for idx, _ in layer_importance_pairs[:num_to_remove]]
                recommendations['layers']['text_encoder'] = recommended_layers
            
            # Recommend sparsity
            recommendations['sparsity']['text_encoder'] = 0.2  # 20% sparsity
        
        # Transformer recommendations
        if transformer_info.get('found', False):
            num_layers = transformer_info['num_layers']
            importance_scores = layer_importance.get('transformer', [])
            
            # Recommend removing least important layers
            if importance_scores:
                layer_importance_pairs = list(enumerate(importance_scores))
                layer_importance_pairs.sort(key=lambda x: x[1])
                
                num_to_remove = max(1, int(num_layers * 0.15))
                recommended_layers = [idx for idx, _ in layer_importance_pairs[:num_to_remove]]
                recommendations['layers']['transformer'] = recommended_layers
            
            # Recommend sparsity
            recommendations['sparsity']['transformer'] = 0.25  # 25% sparsity
        
        # VAE recommendations (be more conservative)
        if vae_info.get('found', False):
            recommendations['sparsity']['vae'] = 0.1  # 10% sparsity
        
        return recommendations
    
    def get_layer_info(self, model: torch.nn.Module, layer_name: str) -> Optional[LayerInfo]:
        """Get detailed information about a specific layer."""
        for name, module in model.named_modules():
            if name == layer_name:
                param_count = sum(p.numel() for p in module.parameters())
                return LayerInfo(
                    name=name,
                    layer_type=type(module).__name__,
                    parameters=param_count,
                    importance_score=self._compute_layer_importance_score(module),
                    can_prune=True
                )
        return None
    
    def get_attention_head_info(self, model: torch.nn.Module, layer_idx: int, head_idx: int) -> Optional[AttentionHeadInfo]:
        """Get information about a specific attention head."""
        # This would require more sophisticated analysis
        return AttentionHeadInfo(
            layer_idx=layer_idx,
            head_idx=head_idx,
            importance_score=self._compute_attention_head_importance_score(model, layer_idx, head_idx),
            attention_pattern=None
        )
    
    def _compute_layer_importance_score(self, module: torch.nn.Module) -> float:
        """Compute importance score for a layer based on parameter statistics."""
        try:
            params = list(module.parameters())
            if not params:
                return 0.5
            
            # Calculate importance based on parameter magnitude and variance
            total_magnitude = 0.0
            total_variance = 0.0
            param_count = 0
            
            for param in params:
                if param.numel() > 0:
                    magnitude = param.abs().mean().item()
                    variance = param.var().item()
                    total_magnitude += magnitude
                    total_variance += variance
                    param_count += 1
            
            if param_count == 0:
                return 0.5
            
            avg_magnitude = total_magnitude / param_count
            avg_variance = total_variance / param_count
            
            # Normalize to 0-1 range
            importance = min(1.0, max(0.0, (avg_magnitude + avg_variance) / 2.0))
            return importance
            
        except Exception as e:
            self.log_debug(f"Error computing layer importance: {e}")
            return 0.5
    
    def _compute_attention_head_importance_score(self, model: torch.nn.Module, layer_idx: int, head_idx: int) -> float:
        """Compute importance score for an attention head."""
        try:
            # Find attention modules
            attention_modules = []
            for name, module in model.named_modules():
                if 'attention' in name.lower() or 'attn' in name.lower():
                    attention_modules.append(module)
            
            if layer_idx < len(attention_modules):
                attention_module = attention_modules[layer_idx]
                
                # Calculate importance based on attention weights
                for name, param in attention_module.named_parameters():
                    if 'weight' in name.lower() and param.dim() >= 2:
                        # Calculate head dimension
                        if hasattr(attention_module, 'num_heads'):
                            head_dim = param.shape[-1] // attention_module.num_heads
                            start_idx = head_idx * head_dim
                            end_idx = start_idx + head_dim
                            
                            if end_idx <= param.shape[-1]:
                                head_weights = param[..., start_idx:end_idx]
                                importance = head_weights.abs().mean().item()
                                return min(1.0, max(0.0, importance))
            
            return 0.5
            
        except Exception as e:
            self.log_debug(f"Error computing attention head importance: {e}")
            return 0.5
