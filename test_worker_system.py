#!/usr/bin/env python3
"""
Test Worker System in Container
==============================

Simple test script to verify the worker system is working correctly
in the Docker container.
"""

import time
import sys
from queue_worker_manager import submit_tensor_task, TaskPriority, wait_for_tasks


def test_task(task_id: str, duration: float = 0.5):
    """Simple test task."""
    print(f"🔧 Processing test task {task_id} for {duration}s...")
    time.sleep(duration)
    return f"Test task {task_id} completed successfully"


def main():
    """Test the worker system."""
    print("🧪 Testing Worker System in Container")
    print("=" * 40)
    
    try:
        # Submit some test tasks
        print("📋 Submitting test tasks...")
        futures = []
        
        for i in range(5):
            future = submit_tensor_task(
                test_task,
                f"test_{i}",
                0.5,
                priority=TaskPriority.NORMAL
            )
            futures.append(future)
            print(f"  ✅ Submitted task {i}")
        
        # Wait for completion
        print("\n⏳ Waiting for tasks to complete...")
        results = wait_for_tasks(futures)
        
        # Check results
        successful = 0
        failed = 0
        
        for i, result in enumerate(results):
            if result.success:
                print(f"  ✅ Task {i}: {result.result}")
                successful += 1
            else:
                print(f"  ❌ Task {i}: Failed - {result.error}")
                failed += 1
        
        print(f"\n📊 Test Results:")
        print(f"  Successful: {successful}")
        print(f"  Failed: {failed}")
        print(f"  Success Rate: {successful/(successful+failed)*100:.1f}%")
        
        if failed == 0:
            print("\n🎉 All tests passed! Worker system is working correctly.")
            return 0
        else:
            print(f"\n⚠️ {failed} tests failed. Worker system may have issues.")
            return 1
            
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
