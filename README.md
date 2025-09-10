# Qwen-Image Model Pruning System

A unified, streamlined pruning system for Qwen-Image models that combines all pruning strategies into a single, seamless pipeline.

## Features

- **Unified Architecture**: Single implementation that handles all pruning strategies
- **Multiple Strategies**: Structured, unstructured, hybrid, and progressive pruning
- **Architecture Preservation**: Maintains original model structure during pruning
- **Quality Monitoring**: Built-in quality evaluation and monitoring
- **Memory Optimization**: Target memory usage optimization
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

### Available Presets

- **conservative**: Minimal pruning with high quality preservation
- **balanced**: Moderate pruning balancing size reduction and quality
- **aggressive**: Maximum pruning for significant size reduction
- **memory_optimized**: Optimized for minimal memory usage
- **progressive**: Step-by-step pruning with quality monitoring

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

## Architecture

The system uses a unified architecture with the following components:

- **UnifiedPruner**: Main pruning orchestrator
- **ModelAnalyzer**: Model structure analysis
- **QualityEvaluator**: Quality assessment
- **MemoryUtils**: Memory management
- **ModelLoader/Saver**: Model I/O operations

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

## Output

The system provides detailed output including:
- Model analysis results
- Pruning configuration
- Pruning progress
- Final metrics (parameter reduction, memory reduction, quality score)
- Pruned model saved to specified output path

## Requirements

- Python 3.8+
- PyTorch
- CUDA (optional, for GPU acceleration)

## License

This project is part of the Qwen-Image model pruning system.
