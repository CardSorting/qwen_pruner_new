#!/usr/bin/env python3
"""
CUDA Compatibility Test for NVIDIA RTX PRO 6000 Blackwell Workstation Edition
This script tests PyTorch CUDA functionality and GPU compatibility.
"""

import torch
import sys

def test_cuda_compatibility():
    """Test CUDA compatibility for RTX PRO 6000 Blackwell GPU."""
    print("🔍 Testing CUDA compatibility for NVIDIA RTX PRO 6000 Blackwell...")
    print("=" * 60)
    
    # Basic PyTorch info
    print(f"📋 PyTorch version: {torch.__version__}")
    print(f"📋 CUDA version: {torch.version.cuda}")
    print(f"📋 cuDNN version: {torch.backends.cudnn.version()}")
    
    # CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"🎯 CUDA available: {cuda_available}")
    
    if not cuda_available:
        print("❌ CUDA is not available. Please check your installation.")
        return False
    
    # GPU information
    device_count = torch.cuda.device_count()
    print(f"🎯 GPU count: {device_count}")
    
    for i in range(device_count):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_capability = torch.cuda.get_device_capability(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        
        print(f"🎯 GPU {i}: {gpu_name}")
        print(f"   Compute Capability: {gpu_capability[0]}.{gpu_capability[1]}")
        print(f"   Memory: {gpu_memory:.1f} GB")
        
        # Check if it's the RTX PRO 6000 Blackwell
        if "RTX PRO 6000" in gpu_name and "Blackwell" in gpu_name:
            print("✅ NVIDIA RTX PRO 6000 Blackwell detected!")
            if gpu_capability[0] >= 9:  # Compute capability 9.0+
                print("✅ Compute capability 9.0+ supported!")
            else:
                print("⚠️  Compute capability may be lower than expected")
    
    # Test tensor operations
    print("\n🧪 Testing tensor operations...")
    try:
        # Create tensors on GPU
        device = torch.device("cuda:0")
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        
        # Matrix multiplication
        z = torch.matmul(x, y)
        
        # Test different operations
        z_sum = z.sum()
        z_mean = z.mean()
        z_std = z.std()
        
        print(f"✅ Matrix multiplication successful: {z.shape}")
        print(f"✅ Sum: {z_sum.item():.2f}")
        print(f"✅ Mean: {z_mean.item():.6f}")
        print(f"✅ Std: {z_std.item():.6f}")
        
        # Test memory operations
        torch.cuda.empty_cache()
        print("✅ Memory operations successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Tensor operations failed: {e}")
        return False

def test_pruning_compatibility():
    """Test if the pruning operations work with the current setup."""
    print("\n🔧 Testing pruning compatibility...")
    
    try:
        # Test basic pruning operations that were failing
        device = torch.device("cuda:0")
        
        # Create a simple model-like tensor
        weight = torch.randn(512, 512, device=device)
        
        # Test magnitude-based pruning (similar to what the pruner does)
        threshold = torch.quantile(torch.abs(weight), 0.1)  # Remove 10%
        mask = torch.abs(weight) > threshold
        pruned_weight = weight * mask.float()
        
        print(f"✅ Pruning operations successful")
        print(f"   Original sparsity: {(weight == 0).float().mean().item():.3f}")
        print(f"   Pruned sparsity: {(pruned_weight == 0).float().mean().item():.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Pruning operations failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 CUDA Compatibility Test for RTX PRO 6000 Blackwell")
    print("=" * 60)
    
    cuda_ok = test_cuda_compatibility()
    pruning_ok = test_pruning_compatibility() if cuda_ok else False
    
    print("\n" + "=" * 60)
    if cuda_ok and pruning_ok:
        print("🎉 All tests passed! Your GPU is ready for pruning.")
        sys.exit(0)
    else:
        print("❌ Some tests failed. Please check the error messages above.")
        sys.exit(1)
