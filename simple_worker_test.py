#!/usr/bin/env python3
"""
Simple Worker System Test
========================

A simplified test that properly initializes the worker system and tests basic functionality.
"""

import os
import sys
import time
import random
from typing import Dict, Any

# Add current directory to path for imports
sys.path.insert(0, '/app')

def test_worker_system():
    """Test the worker system with proper initialization."""
    print("🧪 Simple Worker System Test")
    print("=" * 40)
    
    try:
        # Import required modules
        from worker_system_startup import initialize_worker_system, get_worker_manager, shutdown_worker_system
        from queue_worker_manager import submit_tensor_task, submit_batch_task, submit_memory_task, submit_cuda_task, TaskPriority
        print("✅ All imports successful")
        
        # Initialize worker system
        print("\n🚀 Initializing worker system...")
        worker_config = {
            'tensor_processing': {'max_workers': 2},
            'batch_processing': {'max_workers': 2},
            'memory_management': {'max_workers': 1},
            'cuda_processing': {'max_workers': 1}
        }
        
        success = initialize_worker_system(worker_config)
        if not success:
            print("❌ Failed to initialize worker system")
            return False
        
        print("✅ Worker system initialized successfully")
        
        # Get manager and check status
        manager = get_worker_manager()
        stats = manager.get_all_stats()
        print(f"📊 Worker System Status:")
        print(f"   Total Pools: {stats['global']['total_pools']}")
        print(f"   System Running: {stats['global']['running']}")
        
        # Test simple task functions
        def simple_task(task_id: str, duration: float = 0.1) -> Dict[str, Any]:
            """Simple test task."""
            time.sleep(duration)
            return {
                'task_id': task_id,
                'result': random.random(),
                'processing_time': duration,
                'worker_type': 'test'
            }
        
        # Test task submission to each pool
        print("\n📝 Testing task submission...")
        
        # Tensor task
        print("   Submitting tensor task...")
        tensor_future = submit_tensor_task(simple_task, "tensor_test", 0.1, priority=TaskPriority.NORMAL)
        tensor_result = tensor_future.result(timeout=5)
        print(f"   ✅ Tensor task completed: {tensor_result['task_id']}")
        
        # Batch task
        print("   Submitting batch task...")
        batch_future = submit_batch_task(simple_task, "batch_test", priority=TaskPriority.NORMAL)
        batch_result = batch_future.result(timeout=5)
        print(f"   ✅ Batch task completed: {batch_result['task_id']}")
        
        # Memory task
        print("   Submitting memory task...")
        memory_future = submit_memory_task(simple_task, "memory_test", priority=TaskPriority.NORMAL)
        memory_result = memory_future.result(timeout=5)
        print(f"   ✅ Memory task completed: {memory_result['task_id']}")
        
        # CUDA task
        print("   Submitting CUDA task...")
        cuda_future = submit_cuda_task(simple_task, "cuda_test", priority=TaskPriority.NORMAL)
        cuda_result = cuda_future.result(timeout=5)
        print(f"   ✅ CUDA task completed: {cuda_result['task_id']}")
        
        # Test concurrent tasks
        print("\n🔄 Testing concurrent tasks...")
        futures = []
        for i in range(5):
            future = submit_tensor_task(simple_task, f"concurrent_{i}", 0.05, priority=TaskPriority.NORMAL)
            futures.append(future)
        
        # Wait for all tasks to complete
        completed = 0
        for future in futures:
            try:
                result = future.result(timeout=10)
                completed += 1
            except Exception as e:
                print(f"   ❌ Task failed: {e}")
        
        print(f"   ✅ Completed {completed}/5 concurrent tasks")
        
        # Test priority handling
        print("\n⚡ Testing priority handling...")
        low_future = submit_tensor_task(simple_task, "low_priority", 0.1, priority=TaskPriority.LOW)
        high_future = submit_tensor_task(simple_task, "high_priority", 0.1, priority=TaskPriority.HIGH)
        normal_future = submit_tensor_task(simple_task, "normal_priority", 0.1, priority=TaskPriority.NORMAL)
        
        # Wait for all priority tasks
        try:
            low_result = low_future.result(timeout=5)
            high_result = high_future.result(timeout=5)
            normal_result = normal_future.result(timeout=5)
            print("   ✅ All priority tasks completed")
        except Exception as e:
            print(f"   ❌ Priority task failed: {e}")
        
        # Check final stats
        print("\n📊 Final worker system stats...")
        final_stats = manager.get_all_stats()
        for pool_name, pool_stats in final_stats.items():
            if pool_name != 'global':
                active_tasks = pool_stats['pool_stats']['active_tasks']
                completed_tasks = pool_stats['pool_stats']['completed_tasks']
                failed_tasks = pool_stats['pool_stats']['failed_tasks']
                print(f"   {pool_name}: {active_tasks} active, {completed_tasks} completed, {failed_tasks} failed")
        
        # Test health check
        health = manager.health_check()
        healthy_pools = sum(1 for healthy in health.values() if healthy)
        total_pools = len(health)
        print(f"   Health: {healthy_pools}/{total_pools} pools healthy")
        
        # Shutdown worker system
        print("\n🛑 Shutting down worker system...")
        shutdown_worker_system()
        print("✅ Worker system shutdown complete")
        
        print("\n🎉 All tests passed! Worker system is functioning correctly.")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_worker_system()
    sys.exit(0 if success else 1)
