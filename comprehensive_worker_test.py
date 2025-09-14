#!/usr/bin/env python3
"""
Comprehensive Worker System Mock Test
=====================================

This script performs comprehensive testing of the worker system including:
- Worker pool initialization
- Task submission and processing
- Concurrent task handling
- Memory management
- Error handling
- Performance monitoring
"""

import os
import sys
import time
import random
import threading
from typing import List, Dict, Any
from concurrent.futures import Future
import traceback

# Add current directory to path for imports
sys.path.insert(0, '/app')

def test_imports():
    """Test that all required modules can be imported."""
    print("🧪 Testing module imports...")
    
    try:
        from worker_system_startup import initialize_worker_system, get_worker_manager, shutdown_worker_system
        from queue_worker_manager import submit_tensor_task, submit_batch_task, submit_memory_task, submit_cuda_task, TaskPriority
        from worker_types import WorkerType
        from logger import LoggerMixin
        print("✅ All imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        traceback.print_exc()
        return False

def mock_tensor_task(task_id: str, duration: float = 0.1, complexity: int = 1) -> Dict[str, Any]:
    """Mock tensor processing task."""
    start_time = time.time()
    
    # Simulate tensor processing work
    result = 0
    for i in range(complexity * 1000):
        result += i * random.random()
    
    # Simulate processing time
    time.sleep(duration)
    
    end_time = time.time()
    return {
        'task_id': task_id,
        'result': result,
        'processing_time': end_time - start_time,
        'complexity': complexity,
        'worker_type': 'tensor_processing'
    }

def mock_batch_task(task_id: str, batch_size: int = 10, duration: float = 0.2) -> Dict[str, Any]:
    """Mock batch processing task."""
    start_time = time.time()
    
    # Simulate batch processing
    batch_results = []
    for i in range(batch_size):
        batch_results.append(i * random.random())
    
    time.sleep(duration)
    
    end_time = time.time()
    return {
        'task_id': task_id,
        'batch_size': batch_size,
        'results': batch_results,
        'processing_time': end_time - start_time,
        'worker_type': 'batch_processing'
    }

def mock_memory_task(task_id: str, memory_mb: int = 10, duration: float = 0.15) -> Dict[str, Any]:
    """Mock memory management task."""
    start_time = time.time()
    
    # Simulate memory allocation and processing
    memory_data = [random.random() for _ in range(memory_mb * 1000)]
    result = sum(memory_data)
    
    time.sleep(duration)
    
    end_time = time.time()
    return {
        'task_id': task_id,
        'memory_mb': memory_mb,
        'result': result,
        'processing_time': end_time - start_time,
        'worker_type': 'memory_management'
    }

def mock_cuda_task(task_id: str, gpu_ops: int = 1000, duration: float = 0.3) -> Dict[str, Any]:
    """Mock CUDA processing task."""
    start_time = time.time()
    
    # Simulate GPU operations
    gpu_result = 0
    for i in range(gpu_ops):
        gpu_result += i * random.random()
    
    time.sleep(duration)
    
    end_time = time.time()
    return {
        'task_id': task_id,
        'gpu_ops': gpu_ops,
        'result': gpu_result,
        'processing_time': end_time - start_time,
        'worker_type': 'cuda_processing'
    }

def test_worker_system_initialization():
    """Test worker system initialization."""
    print("\n🚀 Testing worker system initialization...")
    
    try:
        # Initialize worker system
        worker_config = {
            'tensor_processing': {'max_workers': 4},
            'batch_processing': {'max_workers': 6},
            'memory_management': {'max_workers': 2},
            'cuda_processing': {'max_workers': 2}
        }
        
        success = initialize_worker_system(worker_config)
        if not success:
            print("❌ Failed to initialize worker system")
            return False
        
        # Get manager and check status
        manager = get_worker_manager()
        stats = manager.get_all_stats()
        
        print(f"✅ Worker system initialized successfully")
        print(f"   Total Pools: {stats['global']['total_pools']}")
        print(f"   System Running: {stats['global']['running']}")
        
        # Check individual pools
        for pool_name, pool_stats in stats.items():
            if pool_name != 'global':
                active_tasks = pool_stats['pool_stats']['active_tasks']
                print(f"   {pool_name}: {active_tasks} active tasks")
        
        return True
        
    except Exception as e:
        print(f"❌ Worker system initialization error: {e}")
        traceback.print_exc()
        return False

def test_single_task_submission():
    """Test single task submission to each worker pool."""
    print("\n📝 Testing single task submission...")
    
    try:
        from queue_worker_manager import submit_tensor_task, submit_batch_task, submit_memory_task, submit_cuda_task, TaskPriority
        
        # Submit one task to each pool
        futures = []
        
        # Tensor task
        tensor_future = submit_tensor_task(mock_tensor_task, "tensor_test_1", 0.1, 1, priority=TaskPriority.NORMAL)
        futures.append(('tensor_processing', tensor_future))
        
        # Batch task
        batch_future = submit_batch_task(mock_batch_task, "batch_test_1", 5, 0.1, priority=TaskPriority.NORMAL)
        futures.append(('batch_processing', batch_future))
        
        # Memory task
        memory_future = submit_memory_task(mock_memory_task, "memory_test_1", 5, 0.1, priority=TaskPriority.NORMAL)
        futures.append(('memory_management', memory_future))
        
        # CUDA task
        cuda_future = submit_cuda_task(mock_cuda_task, "cuda_test_1", 500, 0.1, priority=TaskPriority.NORMAL)
        futures.append(('cuda_processing', cuda_future))
        
        # Wait for all tasks to complete
        results = []
        for pool_name, future in futures:
            try:
                result = future.result(timeout=10)
                results.append((pool_name, result))
                print(f"✅ {pool_name}: Task completed - {result['task_id']}")
            except Exception as e:
                print(f"❌ {pool_name}: Task failed - {e}")
                return False
        
        print(f"✅ All single tasks completed successfully ({len(results)} tasks)")
        return True
        
    except Exception as e:
        print(f"❌ Single task submission error: {e}")
        traceback.print_exc()
        return False

def test_concurrent_task_processing():
    """Test concurrent task processing across all worker pools."""
    print("\n🔄 Testing concurrent task processing...")
    
    try:
        from queue_worker_manager import submit_tensor_task, submit_batch_task, submit_memory_task, submit_cuda_task, TaskPriority
        
        # Submit multiple tasks concurrently
        futures = []
        task_count = 20
        
        start_time = time.time()
        
        for i in range(task_count):
            # Distribute tasks across different pools
            if i % 4 == 0:
                future = submit_tensor_task(mock_tensor_task, f"tensor_concurrent_{i}", 0.05, 1, priority=TaskPriority.NORMAL)
                futures.append(('tensor_processing', future))
            elif i % 4 == 1:
                future = submit_batch_task(mock_batch_task, f"batch_concurrent_{i}", 3, 0.05, priority=TaskPriority.NORMAL)
                futures.append(('batch_processing', future))
            elif i % 4 == 2:
                future = submit_memory_task(mock_memory_task, f"memory_concurrent_{i}", 2, 0.05, priority=TaskPriority.NORMAL)
                futures.append(('memory_management', future))
            else:
                future = submit_cuda_task(mock_cuda_task, f"cuda_concurrent_{i}", 200, 0.05, priority=TaskPriority.NORMAL)
                futures.append(('cuda_processing', future))
        
        # Wait for all tasks to complete
        completed_tasks = 0
        failed_tasks = 0
        
        for pool_name, future in futures:
            try:
                result = future.result(timeout=15)
                completed_tasks += 1
            except Exception as e:
                print(f"❌ {pool_name}: Concurrent task failed - {e}")
                failed_tasks += 1
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"✅ Concurrent processing completed:")
        print(f"   Completed tasks: {completed_tasks}")
        print(f"   Failed tasks: {failed_tasks}")
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Average time per task: {total_time/task_count:.3f}s")
        
        return failed_tasks == 0
        
    except Exception as e:
        print(f"❌ Concurrent task processing error: {e}")
        traceback.print_exc()
        return False

def test_priority_handling():
    """Test task priority handling."""
    print("\n⚡ Testing task priority handling...")
    
    try:
        from queue_worker_manager import submit_tensor_task, TaskPriority
        
        # Submit tasks with different priorities
        futures = []
        
        # Low priority task (should be processed last)
        low_future = submit_tensor_task(mock_tensor_task, "low_priority", 0.1, 1, priority=TaskPriority.LOW)
        futures.append(('low', low_future))
        
        # High priority task (should be processed first)
        high_future = submit_tensor_task(mock_tensor_task, "high_priority", 0.1, 1, priority=TaskPriority.HIGH)
        futures.append(('high', high_future))
        
        # Normal priority task
        normal_future = submit_tensor_task(mock_tensor_task, "normal_priority", 0.1, 1, priority=TaskPriority.NORMAL)
        futures.append(('normal', normal_future))
        
        # Wait for all tasks to complete
        results = []
        for priority, future in futures:
            try:
                result = future.result(timeout=10)
                results.append((priority, result))
                print(f"✅ {priority} priority task completed: {result['task_id']}")
            except Exception as e:
                print(f"❌ {priority} priority task failed: {e}")
                return False
        
        print(f"✅ Priority handling test completed ({len(results)} tasks)")
        return True
        
    except Exception as e:
        print(f"❌ Priority handling error: {e}")
        traceback.print_exc()
        return False

def test_worker_system_stats():
    """Test worker system statistics and monitoring."""
    print("\n📊 Testing worker system statistics...")
    
    try:
        manager = get_worker_manager()
        
        # Get comprehensive stats
        stats = manager.get_all_stats()
        health = manager.health_check()
        
        print("📈 Worker System Statistics:")
        print(f"   Global Stats: {stats['global']}")
        
        for pool_name, pool_stats in stats.items():
            if pool_name != 'global':
                pool_health = health.get(pool_name, False)
                health_status = "✅ Healthy" if pool_health else "❌ Unhealthy"
                print(f"   {pool_name}: {health_status}")
                print(f"     Active Tasks: {pool_stats['pool_stats']['active_tasks']}")
                print(f"     Completed Tasks: {pool_stats['pool_stats']['completed_tasks']}")
                print(f"     Failed Tasks: {pool_stats['pool_stats']['failed_tasks']}")
        
        # Test health check
        overall_health = manager.health_check()
        healthy_pools = sum(1 for healthy in overall_health.values() if healthy)
        total_pools = len(overall_health)
        
        print(f"✅ Health Check: {healthy_pools}/{total_pools} pools healthy")
        
        return healthy_pools == total_pools
        
    except Exception as e:
        print(f"❌ Statistics test error: {e}")
        traceback.print_exc()
        return False

def test_error_handling():
    """Test error handling in worker system."""
    print("\n🛡️ Testing error handling...")
    
    try:
        from queue_worker_manager import submit_tensor_task, TaskPriority
        
        def failing_task(task_id: str) -> Dict[str, Any]:
            """Task that always fails."""
            raise ValueError(f"Intentional failure for task {task_id}")
        
        # Submit a failing task
        future = submit_tensor_task(failing_task, "failing_task", priority=TaskPriority.NORMAL)
        
        try:
            result = future.result(timeout=5)
            print("❌ Expected task to fail, but it succeeded")
            return False
        except Exception as e:
            print(f"✅ Task failed as expected: {type(e).__name__}: {e}")
        
        # Check that the system is still healthy after failure
        manager = get_worker_manager()
        health = manager.health_check()
        healthy_pools = sum(1 for healthy in health.values() if healthy)
        
        print(f"✅ System health after error: {healthy_pools}/{len(health)} pools healthy")
        
        return healthy_pools == len(health)
        
    except Exception as e:
        print(f"❌ Error handling test failed: {e}")
        traceback.print_exc()
        return False

def test_worker_system_shutdown():
    """Test graceful worker system shutdown."""
    print("\n🛑 Testing worker system shutdown...")
    
    try:
        from worker_system_startup import shutdown_worker_system
        
        # Shutdown the worker system
        shutdown_worker_system()
        print("✅ Worker system shutdown completed")
        
        # Try to get manager after shutdown (should fail)
        try:
            manager = get_worker_manager()
            print("❌ Manager should not be available after shutdown")
            return False
        except RuntimeError as e:
            print(f"✅ Manager correctly unavailable after shutdown: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ Shutdown test error: {e}")
        traceback.print_exc()
        return False

def main():
    """Run comprehensive worker system tests."""
    print("🧪 Comprehensive Worker System Mock Test")
    print("=" * 50)
    
    test_results = []
    
    # Run all tests
    tests = [
        ("Module Imports", test_imports),
        ("Worker System Initialization", test_worker_system_initialization),
        ("Single Task Submission", test_single_task_submission),
        ("Concurrent Task Processing", test_concurrent_task_processing),
        ("Priority Handling", test_priority_handling),
        ("Worker System Statistics", test_worker_system_stats),
        ("Error Handling", test_error_handling),
        ("Worker System Shutdown", test_worker_system_shutdown),
    ]
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            test_results.append((test_name, result))
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"\n{status}: {test_name}")
        except Exception as e:
            print(f"\n❌ FAILED: {test_name} - {e}")
            test_results.append((test_name, False))
    
    # Print summary
    print("\n" + "="*50)
    print("📋 TEST SUMMARY")
    print("="*50)
    
    passed = sum(1 for _, result in test_results if result)
    total = len(test_results)
    
    for test_name, result in test_results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{status}: {test_name}")
    
    print(f"\n🎯 Overall Result: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Worker system is functioning correctly.")
        return 0
    else:
        print("⚠️ Some tests failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
