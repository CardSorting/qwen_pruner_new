#!/usr/bin/env python3
"""
Test script to verify the new flat structure works correctly.
"""

import sys
import os

def test_new_imports():
    """Test that all new modules can be imported without circular dependencies."""
    print("Testing new flat structure imports...")
    
    try:
        # Test core modules
        import config
        print("✓ config.py imported successfully")
        
        import pruning_types
        print("✓ pruning_types.py imported successfully")
        
        import logger
        print("✓ logger.py imported successfully")
        
        # Test main modules
        import model_analyzer
        print("✓ model_analyzer.py imported successfully")
        
        import structured_pruner
        print("✓ structured_pruner.py imported successfully")
        
        import unstructured_pruner
        print("✓ unstructured_pruner.py imported successfully")
        
        import hybrid_pruner
        print("✓ hybrid_pruner.py imported successfully")
        
        import progressive_pruner
        print("✓ progressive_pruner.py imported successfully")
        
        import quality_evaluator
        print("✓ quality_evaluator.py imported successfully")
        
        # Test utility modules
        import memory_utils
        print("✓ memory_utils.py imported successfully")
        
        import model_utils
        print("✓ model_utils.py imported successfully")
        
        import utils
        print("✓ utils.py imported successfully")
        
        # Test main entry point
        import qwen_pruner
        print("✓ qwen_pruner.py imported successfully")
        
        print("\n✅ All new imports successful! No circular dependencies detected.")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_new_functionality():
    """Test basic functionality of new components."""
    print("\nTesting new functionality...")
    
    try:
        # Test configuration
        from config import create_pruning_presets, PruningConfig, PruningStrategy
        presets = create_pruning_presets()
        print(f"✓ Created {len(presets)} pruning presets")
        
        # Test types
        from pruning_types import PruningMetrics, ModelAnalysis
        metrics = PruningMetrics(
            original_parameters=1000000,
            pruned_parameters=800000,
            parameter_reduction=0.2,
            original_memory_gb=4.0,
            pruned_memory_gb=3.2,
            memory_reduction=0.2,
            inference_time_seconds=1.0,
            memory_peak_gb=3.2,
            quality_score=0.8,
            layers_removed=2,
            attention_heads_removed=4,
            sparsity_applied=0.1
        )
        print("✓ Created PruningMetrics object")
        
        # Test logger
        from logger import setup_logger, get_logger
        logger = setup_logger()
        logger.info("Test log message")
        print("✓ Logger setup and usage successful")
        
        # Test utilities
        from utils import format_number, format_memory
        formatted_num = format_number(1500000)
        formatted_mem = format_memory(1024**3)
        print(f"✓ Utility functions work: {formatted_num}, {formatted_mem}")
        
        # Test pruner classes
        from structured_pruner import StructuredPruner
        from unstructured_pruner import UnstructuredPruner
        from hybrid_pruner import HybridPruner
        from progressive_pruner import ProgressivePruner
        
        structured = StructuredPruner()
        unstructured = UnstructuredPruner()
        hybrid = HybridPruner()
        progressive = ProgressivePruner()
        
        print("✓ All pruner classes instantiated successfully")
        
        print("\n✅ New functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Functionality test error: {e}")
        return False

def test_entry_point():
    """Test the main entry point."""
    print("\nTesting entry point...")
    
    try:
        # Test help functionality
        import qwen_pruner
        
        # Check if main function exists
        if hasattr(qwen_pruner, 'main'):
            print("✓ Main function found")
        else:
            print("❌ Main function not found")
            return False
        
        # Check if QwenPruner class exists
        if hasattr(qwen_pruner, 'QwenPruner'):
            print("✓ QwenPruner class found")
        else:
            print("❌ QwenPruner class not found")
            return False
        
        print("✅ Entry point tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Entry point test error: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("QWEN-IMAGE PRUNING SYSTEM - NEW STRUCTURE TEST")
    print("=" * 60)
    
    # Run tests
    import_success = test_new_imports()
    functionality_success = test_new_functionality()
    entry_point_success = test_entry_point()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    if import_success and functionality_success and entry_point_success:
        print("🎉 ALL TESTS PASSED!")
        print("✅ The new flat structure is working correctly.")
        print("✅ No circular dependencies detected.")
        print("✅ All modules can be imported successfully.")
        print("✅ Basic functionality is working.")
        print("✅ Entry point is properly configured.")
        return 0
    else:
        print("❌ SOME TESTS FAILED!")
        print("Please check the errors above and fix them.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
