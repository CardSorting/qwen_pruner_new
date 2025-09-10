# Qwen-Image Model Pruning System

A unified, streamlined pruning system for Qwen-Image models that combines all pruning strategies into a single, seamless pipeline with advanced CPU and GPU memory management.

## Features

- **Unified Architecture**: Single implementation that handles all pruning strategies
- **Multiple Strategies**: Structured, unstructured, hybrid, and progressive pruning
- **Architecture Preservation**: Maintains original model structure during pruning
- **Quality Monitoring**: Built-in quality evaluation and monitoring
- **Advanced Memory Management**: Comprehensive CPU and GPU memory optimization
- **Device-Aware Pruning**: Automatic CPU/GPU detection and optimization
- **Unique Model Naming**: Timestamped output to prevent overwriting
- **Easy Configuration**: Preset configurations and command-line interface

## Quick Start

### Basic Usage

```bash
# Analyze model structure
python unified_pruner.py --model_path /path/to/model --analyze_only

# Prune with preset
python unified_pruner.py --model_path /path/to/model --preset aggressive

# Custom pruning
python unified_pruner.py --model_path /path/to/model --text_encoder_sparsity 0.3 --transformer_sparsity 0.4

# List available presets
python unified_pruner.py --list_presets
```

### Troubleshooting Usage

```bash
# Use dummy model for testing when real model can't be loaded
python unified_pruner.py --model_path /path/to/model --preset aggressive --use_dummy_model

# Force CPU processing if GPU loading fails
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu

# Combine CPU processing with dummy model for testing
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --use_dummy_model

# Analyze only with dummy model
python unified_pruner.py --model_path /path/to/model --analyze_only --use_dummy_model
```

### Available Presets

- **conservative**: Minimal pruning with high quality preservation
- **balanced**: Moderate pruning balancing size reduction and quality
- **aggressive**: Maximum pruning for significant size reduction
- **memory_optimized**: Optimized for minimal memory usage
- **progressive**: Step-by-step pruning with quality monitoring

## Model Setup

### Downloading Models from CivitAI

To use this pruning system, you'll need to download Qwen-Image models and place them in the correct directory structure.

#### 1. Create Model Directory
```bash
mkdir -p ./model
```

#### 2. Download from CivitAI using wget
You can download models directly from CivitAI using their API. Here's an example:

```bash
# Download a Qwen-Image model from CivitAI
wget -O ./model/model.safetensors "https://civitai.com/api/download/models/324692?type=Model&format=SafeTensor&size=pruned&fp=fp16"

# Or download with curl if wget is not available
curl -L -o ./model/model.safetensors "https://civitai.com/api/download/models/324692?type=Model&format=SafeTensor&size=pruned&fp=fp16"
```

#### 3. Alternative: Manual Download from CivitAI
1. Visit [CivitAI](https://civitai.com) and search for Qwen-Image models
2. Find the model you want and copy the download URL
3. Use wget or curl to download directly:
   ```bash
   # Replace MODEL_ID with the actual model ID from CivitAI
   wget -O ./model/model.safetensors "https://civitai.com/api/download/models/MODEL_ID?type=Model&format=SafeTensor&size=pruned&fp=fp16"
   ```

#### 4. Alternative: Download with Hugging Face CLI
```bash
# Install huggingface-hub if not already installed
pip install huggingface-hub

# Download model to the correct path
huggingface-cli download --local-dir ./model Qwen/Qwen2-VL-2B-Instruct
```

#### 5. Verify Model Structure
```bash
# Check if model files are in the correct location
ls -la ./model/

# Test model loading
python unified_pruner.py --model_path ./model --analyze_only
```

#### 6. Supported Model Formats
The system supports various model formats:
- **Safetensors** (`.safetensors`) - Recommended for safety and performance
- **PyTorch** (`.pt`, `.pth`) - Standard PyTorch model files
- **Hugging Face** - Models from Hugging Face Hub
- **Diffusion models** - Models compatible with diffusers library

#### 7. Model Directory Structure
Your model directory should look like this:
```
./model/
├── model.safetensors          # Main model weights
├── config.json               # Model configuration
├── tokenizer.json            # Tokenizer configuration (if applicable)
├── tokenizer_config.json     # Tokenizer settings (if applicable)
└── other_model_files...      # Additional model files
```

#### 8. Using Downloaded Models
Once your model is in place, you can use it with the pruning system:
```bash
# Analyze the model structure
python unified_pruner.py --model_path ./model --analyze_only

# Prune with a preset
python unified_pruner.py --model_path ./model --preset balanced
```

#### 9. CivitAI Download URL Format
CivitAI download URLs follow this pattern:
```
https://civitai.com/api/download/models/{MODEL_ID}?type=Model&format={FORMAT}&size={SIZE}&fp={PRECISION}
```

Where:
- `MODEL_ID`: The unique identifier for the model on CivitAI
- `FORMAT`: `SafeTensor`, `PickleTensor`, or `Other`
- `SIZE`: `pruned`, `full`, or specific size variant
- `PRECISION`: `fp16`, `fp32`, or `bf16`

Example for different formats:
```bash
# Download as SafeTensor format
wget -O ./model/model.safetensors "https://civitai.com/api/download/models/324692?type=Model&format=SafeTensor&size=pruned&fp=fp16"

# Download as PickleTensor format
wget -O ./model/model.pt "https://civitai.com/api/download/models/324692?type=Model&format=PickleTensor&size=pruned&fp=fp16"
```

## Advanced Memory Management

### GPU Memory Management

The system provides multiple levels of GPU memory management for handling large models:

#### 1. Memory Efficient Pruning
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --memory_efficient
```

#### 2. Ultra-Aggressive Memory Management
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --ultra_aggressive_memory
```

#### 3. Extreme Memory Management
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --extreme_memory
```

#### 4. Mega Ultra-Conservative Pinhole Memory Management
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --pinhole_memory
```

#### 5. Nano Chunking for Extreme OOM Prevention
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --nano_memory
```

#### 6. Pico Chunking for Ultimate OOM Prevention
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --pico_memory
```

### CPU-Based Pruning

For models that can't fit in GPU memory, the system provides advanced CPU-based pruning:

#### Basic CPU Pruning
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu
```

#### Advanced CPU Pruning
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --advanced_cpu
```

#### CPU Optimization Levels

**Level 0 (Basic)**: Minimal memory management
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --advanced_cpu --cpu_optimization 0
```

**Level 1 (Memory)**: Memory-optimized processing
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --advanced_cpu --cpu_optimization 1 --cpu_chunk_size 500000 --cpu_sample_size 50000
```

**Level 2 (Balanced)**: Default balanced settings
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --advanced_cpu --cpu_optimization 2
```

**Level 3 (Performance)**: Performance-optimized processing
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --advanced_cpu --cpu_optimization 3 --cpu_chunk_size 2000000 --cpu_sample_size 200000
```

**Level 4 (High-Performance)**: Maximum performance for high-memory systems (200GB+ RAM)
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --high_performance_cpu
```

**Auto-Detection**: The system automatically detects high-memory systems and optimizes accordingly
```bash
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --advanced_cpu
```

## Memory Management Hierarchy

### GPU Memory Management Levels

| Level | Chunk Size | Memory Threshold | Memory Fraction | Use Case |
|-------|------------|------------------|-----------------|----------|
| Standard | 5M-10M | 90% | 95% | Normal processing |
| Memory Efficient | 5M | 90% | 95% | Basic memory optimization |
| Ultra-Aggressive | 5M | 90% | 95% | Emergency cleanup |
| Extreme | 1M | 85% | 80% | Micro-chunking |
| Pinhole | 100K | 75% | 70% | Ultra-conservative |
| Nano | 10K | 70% | 60% | Extreme OOM prevention |
| Pico | 1K | 65% | 50% | Ultimate OOM prevention |

### CPU Memory Management Levels

| Level | Chunk Size | Sample Size | GC Rounds | Use Case |
|-------|------------|-------------|-----------|----------|
| 0 (Basic) | 1M | 100K | 1 | Simple processing |
| 1 (Memory) | 500K | 50K | 3 | Memory-constrained |
| 2 (Balanced) | 1M | 100K | 3 | Default balanced |
| 3 (Performance) | 2M | 200K | 5 | High-performance |
| 4 (High-Performance) | 10M | 1M | 5 | High-memory systems (200GB+ RAM) |

## Pruning Strategies

### 1. Structured Pruning
Removes entire components (layers, attention heads):
```bash
python unified_pruner.py --strategy structured --text_encoder_layers 2 4 --transformer_layers 1 3
```

### 2. Unstructured Pruning
Removes individual weights based on importance:
```bash
python unified_pruner.py --strategy unstructured --text_encoder_sparsity 0.3 --transformer_sparsity 0.4
```

### 3. Hybrid Pruning (Default)
Combines structured and unstructured pruning:
```bash
python unified_pruner.py --strategy hybrid --text_encoder_layers 2 4 --text_encoder_sparsity 0.2
```

### 4. Progressive Pruning
Step-by-step pruning with quality monitoring:
```bash
python unified_pruner.py --strategy progressive --progressive_steps 8 --evaluation_interval 2
```

## Configuration Options

### Memory and Quality
- `--target_memory`: Target memory usage in GB
- `--max_quality_loss`: Maximum acceptable quality loss (0.0-1.0)

### Pruning Methods
- `magnitude`: Based on weight magnitude (default)
- `gradient`: Based on gradient information
- `activation`: Based on activation patterns

### Component-Specific Options
- `--text_encoder_sparsity`: Text encoder sparsity (0.0-1.0)
- `--transformer_sparsity`: Transformer sparsity (0.0-1.0)
- `--vae_sparsity`: VAE sparsity (0.0-1.0)
- `--text_encoder_layers`: Text encoder layers to remove
- `--transformer_layers`: Transformer layers to remove
- `--attention_heads`: Attention heads to remove

### Architecture Preservation
- `--preserve_architecture`: Preserve model architecture during pruning (default: True)

### Memory Management Options
- `--memory_efficient`: Enable memory-efficient pruning
- `--ultra_aggressive_memory`: Enable ultra-aggressive memory management
- `--extreme_memory`: Enable extreme memory management with micro-chunking
- `--pinhole_memory`: Enable mega ultra-conservative pinhole memory management
- `--nano_memory`: Enable nano chunking for extreme OOM prevention
- `--pico_memory`: Enable pico chunking for ultimate OOM prevention

### CPU Pruning Options
- `--force_cpu`: Force CPU-based processing
- `--advanced_cpu`: Enable advanced CPU-based pruning
- `--cpu_chunk_size`: Set CPU chunk size (default: 1M)
- `--cpu_sample_size`: Set CPU sample size (default: 100K)
- `--cpu_optimization`: Set CPU optimization level (0-3, default: 2)

### Model Saving Options
- `--no_unique_names`: Disable unique model naming (models will overwrite existing ones)

## Architecture Preservation

The pruning system is designed to maintain the original model architecture during pruning operations. This ensures:

- **Consistent Model Structure**: The pruned model has the same layer structure as the original
- **Parameter Shape Preservation**: All parameter tensors maintain their original shapes
- **Compatibility**: The pruned model can be used as a drop-in replacement for the original

### How It Works

1. **Structured Pruning**: Instead of removing layers, they are masked (zeroed out) to preserve architecture
2. **Attention Head Removal**: Attention heads are masked rather than removed to maintain tensor dimensions
3. **Unstructured Pruning**: Individual weights are zeroed while preserving parameter shapes
4. **Validation**: Built-in validation ensures architecture is preserved after pruning

### Benefits

- **No Model Conversion**: The pruned model maintains the same architecture as the original
- **Drop-in Replacement**: Can be used without code changes in existing pipelines
- **Consistent Interface**: Same input/output shapes and model structure
- **Debugging Friendly**: Easier to debug and analyze compared to restructured models

## Device-Aware Processing

The system automatically detects the device (CPU/GPU) and optimizes processing accordingly:

### GPU Processing
- Automatic GPU memory management
- Chunked processing for large parameters
- Dynamic memory cleanup
- Emergency memory management

### CPU Processing
- Direct CPU-based pruning without GPU transfer
- CPU-optimized memory management
- Configurable optimization levels
- Real-time memory monitoring

## Unique Model Naming

The system automatically generates unique, descriptive model names to prevent overwriting:

```
qwen-image-model-pruned_2025-09-10_08-30-15_aggressive_60.0%_text_encoder_40.0%_transformer
```

Format: `{base_name}_{timestamp}_{preset}_{text_encoder_sparsity}_{transformer_sparsity}`

## Architecture

The system uses a unified architecture with the following components:

- **UnifiedPruner**: Main pruning orchestrator with advanced memory management
- **ModelAnalyzer**: Model structure analysis with component detection
- **QualityEvaluator**: Quality assessment and monitoring
- **MemoryUtils**: Advanced memory management utilities
- **ModelLoader/Saver**: Model I/O operations with device-aware loading

## File Structure

```
├── unified_pruner.py          # Main unified pruning implementation
├── main.py                    # Entry point
├── run_pruning.py            # Alternative entry point
├── config.py                 # Configuration management
├── pruning_types.py          # Type definitions
├── logger.py                 # Logging utilities
├── model_analyzer.py         # Model analysis
├── quality_evaluator.py      # Quality evaluation
├── memory_utils.py           # Memory utilities
├── model_utils.py            # Model I/O utilities
└── utils.py                  # General utilities
```

## Examples

### Memory Optimization
```bash
# Target 4GB memory usage
python unified_pruner.py --model_path /path/to/model --target_memory 4.0
```

### Quality-Focused Pruning
```bash
# Conservative pruning with minimal quality loss
python unified_pruner.py --model_path /path/to/model --preset conservative --max_quality_loss 0.05
```

### Aggressive Size Reduction
```bash
# Maximum size reduction
python unified_pruner.py --model_path /path/to/model --preset aggressive --max_quality_loss 0.2
```

### Extreme Memory Constraints
```bash
# Ultimate memory management for very large models
python unified_pruner.py --model_path /path/to/model --preset aggressive --pico_memory --nano_memory --pinhole_memory --extreme_memory --ultra_aggressive_memory --memory_efficient
```

### CPU-Only Processing
```bash
# Advanced CPU processing with performance optimization
python unified_pruner.py --model_path /path/to/model --preset aggressive --force_cpu --advanced_cpu --cpu_optimization 3 --cpu_chunk_size 2000000 --cpu_sample_size 200000
```

### Hybrid Memory Management
```bash
# Combine multiple memory management strategies
python unified_pruner.py --model_path /path/to/model --preset aggressive --memory_efficient --ultra_aggressive_memory --extreme_memory --verbose
```

## Output

The system provides detailed output including:
- Model analysis results
- Pruning configuration
- Memory management status
- Pruning progress with device information
- Final metrics (parameter reduction, memory reduction, quality score)
- Unique pruned model saved to timestamped output path

## Requirements

- Python 3.8+
- PyTorch
- CUDA (optional, for GPU acceleration)
- psutil (for CPU memory monitoring)

## Troubleshooting

### GPU Out of Memory
1. Try `--memory_efficient` for basic memory optimization
2. Use `--ultra_aggressive_memory` for emergency cleanup
3. Apply `--extreme_memory` for micro-chunking
4. Use `--pinhole_memory` for ultra-conservative processing
5. Try `--nano_memory` or `--pico_memory` for extreme OOM prevention
6. Fall back to `--force_cpu --advanced_cpu` for CPU-only processing

### CPU Memory Issues
1. Use `--cpu_optimization 1` for memory-constrained scenarios
2. Reduce `--cpu_chunk_size` and `--cpu_sample_size`
3. Use `--cpu_optimization 0` for basic processing

### Model Loading Issues
1. Use `--force_cpu` if GPU loading fails
2. Check model path and permissions
3. Ensure sufficient disk space for model files
4. Use `--use_dummy_model` for testing when real models can't be loaded
5. Check that required libraries (transformers, diffusers, safetensors) are installed

### Component Detection Issues
1. For Qwen-Image models, the system automatically detects the integrated architecture
2. Text processing is handled within the main transformer, not as a separate component
3. The system provides detailed debug output to show component detection results

## Recent Improvements

### Enhanced Model Loading (v2.1)
- **CPU Compatibility**: Full support for CPU-based model loading
- **Multiple Loading Methods**: 8 different loading strategies with automatic fallback
- **Better Error Handling**: Detailed error messages with helpful troubleshooting tips
- **Library Detection**: Automatic detection of available libraries (transformers, diffusers, safetensors)
- **Dummy Model Support**: Built-in dummy model creation for testing when real models can't be loaded

### Qwen-Image Model Support (v2.1)
- **Architecture Detection**: Automatic detection of Qwen-Image model structure
- **Integrated Components**: Proper handling of text processing integrated into main transformer
- **Component Mapping**: Smart mapping of traditional component names to Qwen-Image architecture
- **Debug Output**: Enhanced debugging to show component detection process

### High-Performance CPU Optimization (v2.2)
- **Auto-Detection**: Automatic detection of high-memory systems (200GB+ RAM)
- **Aggressive Chunking**: 10M parameter chunks for maximum throughput
- **Reduced Overhead**: Less frequent memory checks for high-memory systems
- **Smart Optimization**: Dynamic chunk sizing based on available memory
- **Performance Levels**: 5 optimization levels from basic to high-performance

### Loading Methods Available
1. **PyTorch Direct**: Direct loading of `.pt` files
2. **Directory Loading**: Loading from model directories with multiple files
3. **Transformers Library**: Support for Hugging Face transformers models
4. **Diffusers Library**: Support for diffusion models (GPU only)
5. **Individual Components**: Loading individual model components separately
6. **Safetensors**: Direct loading of safetensors files
7. **PyTorch Files**: Loading of `.pth` and `.bin` files
8. **Dummy Model**: Fallback dummy model for testing

### Error Messages and Debugging
The system now provides comprehensive error messages including:
- Model path details and directory contents
- Available libraries and their status
- Device information (CPU/GPU)
- Helpful tips for troubleshooting
- Step-by-step loading method attempts

### Common Issues Fixed

#### "Failed to load model with any method"
**Problem**: Model loading fails on CPU with diffusion models
**Solution**: 
- Enhanced CPU-compatible loading methods
- Automatic fallback to transformers library
- Support for individual component loading
- Use `--use_dummy_model` for testing

#### "Text encoder not found, skipping layer removal"
**Problem**: Component detection fails for Qwen-Image models
**Solution**:
- Automatic Qwen-Image architecture detection
- Smart component mapping for integrated models
- Enhanced debug output for component detection
- Proper handling of text processing within main transformer

#### "CPU not supported by diffusers"
**Problem**: Diffusers library doesn't support CPU loading
**Solution**:
- Automatic fallback to CPU-compatible methods
- Individual component loading for diffusion models
- Enhanced error handling with helpful tips
- Multiple loading strategies with graceful degradation

## License

This project is part of the Qwen-Image model pruning system.