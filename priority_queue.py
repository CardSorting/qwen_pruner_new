#!/usr/bin/env python3
"""
Priority Queue Implementation
============================

This module provides a thread-safe priority queue implementation for tasks.
It has no dependencies on other worker system modules.
"""

import queue
import threading
import time
from typing import Dict, Optional
from worker_types import Task, TaskPriority, QueueStats


class PriorityQueue:
    """Thread-safe priority queue for tasks."""
    
    def __init__(self):
        self._queues = {
            priority: queue.Queue() 
            for priority in TaskPriority
        }
        self._lock = threading.Lock()
        self._total_tasks = 0
        self._task_timestamps = {}  # Track when tasks were added
    
    def put(self, task: Task):
        """Add a task to the appropriate priority queue."""
        with self._lock:
            self._queues[task.priority].put(task)
            self._total_tasks += 1
            self._task_timestamps[task.id] = time.time()
    
    def get(self, timeout: Optional[float] = None) -> Optional[Task]:
        """Get the highest priority task available."""
        with self._lock:
            for priority in TaskPriority:
                try:
                    task = self._queues[priority].get(timeout=timeout if priority == TaskPriority.CRITICAL else 0)
                    self._total_tasks -= 1
                    if task.id in self._task_timestamps:
                        del self._task_timestamps[task.id]
                    return task
                except queue.Empty:
                    continue
            return None
    
    def empty(self) -> bool:
        """Check if all queues are empty."""
        with self._lock:
            return all(q.empty() for q in self._queues.values())
    
    def size(self) -> int:
        """Get total number of tasks in all queues."""
        with self._lock:
            return self._total_tasks
    
    def get_stats(self) -> Dict[str, int]:
        """Get statistics about queue sizes."""
        with self._lock:
            return {
                priority.name.lower(): q.qsize() 
                for priority, q in self._queues.items()
            }
    
    def get_detailed_stats(self) -> QueueStats:
        """Get detailed queue statistics."""
        with self._lock:
            tasks_by_priority = {
                priority.name.lower(): q.qsize() 
                for priority, q in self._queues.items()
            }
            
            # Calculate task ages
            current_time = time.time()
            oldest_task_age = 0.0
            newest_task_age = 0.0
            
            if self._task_timestamps:
                ages = [current_time - timestamp for timestamp in self._task_timestamps.values()]
                oldest_task_age = max(ages) if ages else 0.0
                newest_task_age = min(ages) if ages else 0.0
            
            return QueueStats(
                total_tasks=self._total_tasks,
                tasks_by_priority=tasks_by_priority,
                oldest_task_age=oldest_task_age,
                newest_task_age=newest_task_age
            )
    
    def clear(self):
        """Clear all tasks from the queue."""
        with self._lock:
            for q in self._queues.values():
                while not q.empty():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
            self._total_tasks = 0
            self._task_timestamps.clear()
    
    def peek(self, priority: Optional[TaskPriority] = None) -> Optional[Task]:
        """Peek at the next task without removing it."""
        with self._lock:
            if priority:
                # Peek at specific priority
                if not self._queues[priority].empty():
                    # This is a bit of a hack since queue.Queue doesn't have peek
                    # We'll get and immediately put back
                    try:
                        task = self._queues[priority].get_nowait()
                        self._queues[priority].put(task)
                        return task
                    except queue.Empty:
                        return None
            else:
                # Peek at highest priority available
                for p in TaskPriority:
                    if not self._queues[p].empty():
                        try:
                            task = self._queues[p].get_nowait()
                            self._queues[p].put(task)
                            return task
                        except queue.Empty:
                            continue
            return None
    
    def get_priority_size(self, priority: TaskPriority) -> int:
        """Get the size of a specific priority queue."""
        with self._lock:
            return self._queues[priority].qsize()
    
    def has_priority_tasks(self, priority: TaskPriority) -> bool:
        """Check if there are tasks in a specific priority queue."""
        with self._lock:
            return not self._queues[priority].empty()


class SimpleQueue:
    """Simple FIFO queue for non-priority tasks."""
    
    def __init__(self):
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._total_tasks = 0
    
    def put(self, task: Task):
        """Add a task to the queue."""
        with self._lock:
            self._queue.put(task)
            self._total_tasks += 1
    
    def get(self, timeout: Optional[float] = None) -> Optional[Task]:
        """Get a task from the queue."""
        try:
            task = self._queue.get(timeout=timeout)
            with self._lock:
                self._total_tasks -= 1
            return task
        except queue.Empty:
            return None
    
    def empty(self) -> bool:
        """Check if the queue is empty."""
        return self._queue.empty()
    
    def size(self) -> int:
        """Get the number of tasks in the queue."""
        with self._lock:
            return self._total_tasks
    
    def get_stats(self) -> Dict[str, int]:
        """Get queue statistics."""
        with self._lock:
            return {'total': self._total_tasks}
    
    def clear(self):
        """Clear all tasks from the queue."""
        with self._lock:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._total_tasks = 0
