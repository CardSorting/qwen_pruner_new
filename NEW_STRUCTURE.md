# New Simplified Architecture

## Current Issues:
- Multiple entry points (main.py, run_pruning.py)
- Deep relative imports (.., ...)
- Over-abstraction with too many nested modules
- Circular dependencies
- Complex import chains

## New Structure:

```
qwen_pruner/
├── main.py                    # Single entry point
├── config.py                  # All configuration in one place
├── types.py                   # All type definitions
├── logger.py                  # Simple logging
├── model_analyzer.py          # Model analysis functionality
├── structured_pruner.py       # Structured pruning
├── unstructured_pruner.py     # Unstructured pruning
├── hybrid_pruner.py          # Hybrid pruning coordinator
├── progressive_pruner.py     # Progressive pruning
├── quality_evaluator.py      # Model quality evaluation
├── memory_utils.py           # Memory utilities
├── model_utils.py            # Model loading/saving utilities
└── utils.py                  # General utilities
```

## Benefits:
- Single entry point
- No relative imports
- Flat structure - easy to understand
- Clear separation of concerns
- No circular dependencies
- Easier to maintain and extend
