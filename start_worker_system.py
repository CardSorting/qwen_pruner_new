#!/usr/bin/env python3
"""
Worker System Startup Script
============================

This script initializes and starts the complete worker system including:
- Queue and worker pool manager
- Worker pool coordinator
- Monitoring system
- Integration with existing pruning components

Run this script to start the worker system before running any pruning operations.
"""

import os
import sys
import time
import signal
import argparse
from typing import Optional, Dict, Any

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from worker_system_startup import (
    initialize_worker_system, 
    get_worker_manager,
    shutdown_worker_system,
    is_worker_system_initialized
)
from worker_pool_coordinator import (
    get_worker_pool_coordinator,
    start_coordinator,
    stop_coordinator
)
from worker_monitor import (
    get_worker_monitor,
    start_monitoring,
    stop_monitoring
)
from logger import LoggerMixin


class WorkerSystemLauncher(LoggerMixin):
    """Launcher for the complete worker system."""
    
    def __init__(self):
        super().__init__()
        self.worker_manager = None
        self.coordinator = None
        self.monitor = None
        self.running = False
        
        # Register signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.log_info(f"Received signal {signum}, shutting down worker system...")
        self.shutdown()
        sys.exit(0)
    
    def start(self, config: Optional[Dict[str, Any]] = None, 
              enable_monitoring: bool = True, 
              monitoring_interval: float = 5.0) -> bool:
        """Start the complete worker system."""
        try:
            self.log_info("🚀 Starting complete worker system...")
            
            # Step 1: Initialize worker system
            self.log_info("📦 Initializing worker pools...")
            if not initialize_worker_system(config):
                self.log_error("Failed to initialize worker system")
                return False
            
            self.worker_manager = get_worker_manager()
            self.log_info("✅ Worker pools initialized")
            
            # Step 2: Start coordinator
            self.log_info("⚖️ Starting worker pool coordinator...")
            self.coordinator = start_coordinator()
            self.log_info("✅ Worker pool coordinator started")
            
            # Step 3: Start monitoring (optional)
            if enable_monitoring:
                self.log_info("🔍 Starting monitoring system...")
                self.monitor = start_monitoring(monitoring_interval)
                self.log_info("✅ Monitoring system started")
            
            self.running = True
            self.log_info("🎉 Complete worker system started successfully!")
            
            # Print system status
            self._print_system_status()
            
            return True
            
        except Exception as e:
            self.log_error(f"Failed to start worker system: {e}")
            self.shutdown()
            return False
    
    def shutdown(self):
        """Shutdown the complete worker system."""
        if not self.running:
            return
        
        self.log_info("🛑 Shutting down worker system...")
        
        try:
            # Stop monitoring
            if self.monitor:
                stop_monitoring()
                self.log_info("✅ Monitoring system stopped")
            
            # Stop coordinator
            if self.coordinator:
                stop_coordinator()
                self.log_info("✅ Worker pool coordinator stopped")
            
            # Shutdown worker system
            shutdown_worker_system()
            self.log_info("✅ Worker pools stopped")
            
            self.running = False
            self.log_info("🎉 Worker system shutdown complete")
            
        except Exception as e:
            self.log_error(f"Error during shutdown: {e}")
    
    def _print_system_status(self):
        """Print current system status."""
        if not self.worker_manager:
            return
        
        try:
            # Get worker pool stats
            stats = self.worker_manager.get_all_stats()
            health = self.worker_manager.health_check()
            
            self.log_info("📊 Worker System Status:")
            self.log_info(f"  Total Pools: {stats['global']['total_pools']}")
            self.log_info(f"  System Running: {stats['global']['running']}")
            
            for pool_name, pool_stats in stats.items():
                if pool_name == 'global':
                    continue
                
                pool_health = health.get(pool_name, False)
                status = "✅" if pool_health else "❌"
                active_tasks = pool_stats['pool_stats']['active_tasks']
                queue_size = sum(pool_stats['queue_stats'].values()) if isinstance(pool_stats['queue_stats'], dict) else pool_stats['queue_stats'].get('total', 0)
                
                self.log_info(f"  {status} {pool_name}: {active_tasks} active, {queue_size} queued")
            
            # Get coordinator stats if available
            if self.coordinator:
                coord_stats = self.coordinator.get_coordination_stats()
                self.log_info(f"  Coordinator: {coord_stats['total_tasks_distributed']} tasks distributed")
            
            # Get monitor stats if available
            if self.monitor:
                system_metrics = self.monitor.get_system_metrics()
                if system_metrics:
                    self.log_info(f"  System Load: {system_metrics.system_load:.2f}")
                    self.log_info(f"  Memory Usage: {system_metrics.memory_usage_mb:.1f}MB")
                    self.log_info(f"  Uptime: {system_metrics.uptime_seconds:.1f}s")
        
        except Exception as e:
            self.log_error(f"Error printing system status: {e}")
    
    def wait_for_completion(self, timeout: Optional[float] = None):
        """Wait for all tasks to complete."""
        if not self.worker_manager:
            return
        
        self.log_info("⏳ Waiting for all tasks to complete...")
        
        start_time = time.time()
        while True:
            # Check if timeout reached
            if timeout and (time.time() - start_time) > timeout:
                self.log_warning(f"Timeout reached ({timeout}s), stopping wait")
                break
            
            # Check if all tasks are complete
            stats = self.worker_manager.get_all_stats()
            total_active = 0
            total_queue = 0
            
            for pool_name, pool_stats in stats.items():
                if pool_name == 'global':
                    continue
                
                total_active += pool_stats['pool_stats']['active_tasks']
                queue_stats = pool_stats['queue_stats']
                if isinstance(queue_stats, dict):
                    total_queue += sum(queue_stats.values())
                else:
                    total_queue += queue_stats.get('total', 0)
            
            if total_active == 0 and total_queue == 0:
                self.log_info("✅ All tasks completed")
                break
            
            self.log_info(f"⏳ Still processing: {total_active} active, {total_queue} queued")
            time.sleep(1.0)
    
    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        status = {
            'running': self.running,
            'worker_manager': self.worker_manager is not None,
            'coordinator': self.coordinator is not None,
            'monitor': self.monitor is not None
        }
        
        if self.worker_manager:
            status['worker_stats'] = self.worker_manager.get_all_stats()
            status['health'] = self.worker_manager.health_check()
        
        if self.coordinator:
            status['coordinator_stats'] = self.coordinator.get_coordination_stats()
        
        if self.monitor:
            status['monitor_metrics'] = self.monitor.get_current_metrics()
            status['system_metrics'] = self.monitor.get_system_metrics()
            status['active_alerts'] = len(self.monitor.get_active_alerts())
        
        return status


def get_worker_config_from_args(args) -> Dict[str, Any]:
    """Get worker configuration from command line arguments."""
    config = {}
    
    if args.tensor_workers:
        config['tensor_processing'] = {'max_workers': args.tensor_workers}
    
    if args.batch_workers:
        config['batch_processing'] = {'max_workers': args.batch_workers}
    
    if args.memory_workers:
        config['memory_management'] = {'max_workers': args.memory_workers}
    
    if args.cuda_workers:
        config['cuda_processing'] = {'max_workers': args.cuda_workers}
    
    return config


def main():
    """Main entry point for the worker system launcher."""
    parser = argparse.ArgumentParser(
        description="Worker System Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start with default configuration
  python start_worker_system.py

  # Start with custom worker counts
  python start_worker_system.py --tensor-workers 8 --batch-workers 12

  # Start without monitoring
  python start_worker_system.py --no-monitoring

  # Start with custom monitoring interval
  python start_worker_system.py --monitoring-interval 10

  # Start and wait for completion
  python start_worker_system.py --wait --timeout 300
        """
    )
    
    # Worker configuration
    parser.add_argument("--tensor-workers", type=int, help="Number of tensor processing workers")
    parser.add_argument("--batch-workers", type=int, help="Number of batch processing workers")
    parser.add_argument("--memory-workers", type=int, help="Number of memory management workers")
    parser.add_argument("--cuda-workers", type=int, help="Number of CUDA processing workers")
    
    # Monitoring configuration
    parser.add_argument("--no-monitoring", action="store_true", help="Disable monitoring system")
    parser.add_argument("--monitoring-interval", type=float, default=5.0, help="Monitoring interval in seconds")
    
    # Runtime options
    parser.add_argument("--wait", action="store_true", help="Wait for all tasks to complete")
    parser.add_argument("--timeout", type=float, help="Timeout for waiting (seconds)")
    parser.add_argument("--status", action="store_true", help="Print status and exit")
    parser.add_argument("--export-metrics", help="Export metrics to file and exit")
    
    args = parser.parse_args()
    
    # Create launcher
    launcher = WorkerSystemLauncher()
    
    # Handle status command
    if args.status:
        if is_worker_system_initialized():
            status = launcher.get_status()
            print("Worker System Status:")
            print(f"  Running: {status['running']}")
            print(f"  Worker Manager: {status['worker_manager']}")
            print(f"  Coordinator: {status['coordinator']}")
            print(f"  Monitor: {status['monitor']}")
            
            if 'active_alerts' in status:
                print(f"  Active Alerts: {status['active_alerts']}")
        else:
            print("Worker system not initialized")
        return 0
    
    # Handle export metrics command
    if args.export_metrics:
        if is_worker_system_initialized():
            monitor = get_worker_monitor()
            monitor.export_metrics(args.export_metrics, hours=24)
            print(f"Metrics exported to {args.export_metrics}")
        else:
            print("Worker system not initialized")
        return 0
    
    # Get configuration
    config = get_worker_config_from_args(args)
    
    # Start worker system
    if not launcher.start(
        config=config,
        enable_monitoring=not args.no_monitoring,
        monitoring_interval=args.monitoring_interval
    ):
        print("❌ Failed to start worker system")
        return 1
    
    try:
        # Wait for completion if requested
        if args.wait:
            launcher.wait_for_completion(args.timeout)
        
        # Keep running if not waiting
        if not args.wait:
            print("✅ Worker system is running. Press Ctrl+C to stop.")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\n🛑 Shutdown requested by user")
        
    finally:
        launcher.shutdown()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
