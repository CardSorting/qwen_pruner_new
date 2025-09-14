#!/usr/bin/env python3
"""
Worker System Types and Data Structures
======================================

This module contains all the data structures, enums, and type definitions
used throughout the worker system. It has no dependencies on other worker
system modules to avoid circular imports.
"""

import time
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum


class TaskPriority(Enum):
    """Task priority levels."""
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4


class WorkerType(Enum):
    """Types of workers available."""
    THREAD = "thread"
    PROCESS = "process"
    CUDA = "cuda"


@dataclass
class Task:
    """Represents a task to be processed."""
    id: str
    function: Callable
    args: Tuple = field(default_factory=tuple)
    kwargs: Dict = field(default_factory=dict)
    priority: TaskPriority = TaskPriority.NORMAL
    timeout: Optional[float] = None
    retries: int = 0
    max_retries: int = 3
    created_at: float = field(default_factory=time.time)
    metadata: Dict = field(default_factory=dict)


@dataclass
class TaskResult:
    """Result of a completed task."""
    task_id: str
    success: bool
    result: Any = None
    error: Optional[Exception] = None
    processing_time: float = 0.0
    worker_id: Optional[str] = None


@dataclass
class WorkerPoolConfig:
    """Configuration for worker pools."""
    name: str
    worker_type: WorkerType
    max_workers: int = 4
    enable_priority_queue: bool = True
    enable_batching: bool = True
    batch_size: int = 10
    batch_timeout: float = 1.0
    enable_monitoring: bool = True
    auto_scale: bool = False
    min_workers: int = 1
    max_workers_limit: int = 16


@dataclass
class WorkerPoolStats:
    """Statistics for a worker pool."""
    tasks_processed: int = 0
    tasks_failed: int = 0
    total_processing_time: float = 0.0
    avg_processing_time: float = 0.0
    worker_utilization: float = 0.0
    active_tasks: int = 0
    completed_tasks: int = 0
    queue_size: int = 0
    running: bool = False


@dataclass
class QueueStats:
    """Statistics for a task queue."""
    total_tasks: int = 0
    tasks_by_priority: Dict[str, int] = field(default_factory=dict)
    oldest_task_age: float = 0.0
    newest_task_age: float = 0.0


@dataclass
class SystemHealth:
    """System health information."""
    timestamp: float = field(default_factory=time.time)
    total_pools: int = 0
    healthy_pools: int = 0
    total_active_tasks: int = 0
    total_queue_size: int = 0
    system_running: bool = False
    pool_health: Dict[str, bool] = field(default_factory=dict)
