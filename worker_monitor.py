#!/usr/bin/env python3
"""
Worker Pool Monitor
==================

This module provides monitoring, health checks, and performance tracking
for the worker pool system. It includes real-time statistics, alerting,
and diagnostic capabilities.
"""

import time
import threading
import json
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from queue_worker_manager import get_queue_worker_manager, TaskResult
from worker_pool_coordinator import get_worker_pool_coordinator
from logger import LoggerMixin


@dataclass
class WorkerPoolMetrics:
    """Metrics for a worker pool."""
    pool_name: str
    timestamp: float
    active_tasks: int
    completed_tasks: int
    failed_tasks: int
    queue_size: int
    worker_count: int
    avg_processing_time: float
    total_processing_time: float
    memory_usage_mb: float
    cpu_usage_percent: float
    is_healthy: bool
    error_count: int
    last_error: Optional[str] = None


@dataclass
class SystemMetrics:
    """Overall system metrics."""
    timestamp: float
    total_pools: int
    healthy_pools: int
    total_active_tasks: int
    total_completed_tasks: int
    total_failed_tasks: int
    total_queue_size: int
    system_load: float
    memory_usage_mb: float
    uptime_seconds: float


@dataclass
class Alert:
    """Alert for worker pool issues."""
    id: str
    timestamp: float
    severity: str  # 'low', 'medium', 'high', 'critical'
    pool_name: str
    message: str
    metric_name: str
    metric_value: Any
    threshold: Any
    resolved: bool = False


class WorkerPoolMonitor(LoggerMixin):
    """Monitor for worker pools with real-time metrics and alerting."""
    
    def __init__(self, monitoring_interval: float = 5.0, alert_thresholds: Optional[Dict] = None):
        super().__init__()
        self.monitoring_interval = monitoring_interval
        self.manager = get_queue_worker_manager()
        self.coordinator = get_worker_pool_coordinator()
        
        # Default alert thresholds
        self.alert_thresholds = alert_thresholds or {
            'high_queue_size': 100,
            'high_processing_time': 30.0,
            'high_error_rate': 0.1,
            'low_worker_utilization': 0.1,
            'high_memory_usage': 1024,  # MB
            'high_cpu_usage': 80.0  # percent
        }
        
        # Monitoring state
        self.running = False
        self.monitoring_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()
        
        # Metrics storage
        self.metrics_history: List[WorkerPoolMetrics] = []
        self.system_metrics_history: List[SystemMetrics] = []
        self.active_alerts: List[Alert] = []
        self.alert_callbacks: List[Callable[[Alert], None]] = []
        
        # Performance tracking
        self.start_time = time.time()
        self.total_metrics_collected = 0
        
        # Thread safety
        self._lock = threading.Lock()
    
    def start_monitoring(self):
        """Start the monitoring system."""
        if self.running:
            return
        
        self.log_info("🔍 Starting worker pool monitoring...")
        self.running = True
        self._shutdown_event.clear()
        
        # Start monitoring thread
        self.monitoring_thread = threading.Thread(
            target=self._monitoring_loop,
            name="worker-monitor",
            daemon=True
        )
        self.monitoring_thread.start()
        
        self.log_info(f"✅ Worker pool monitoring started (interval: {self.monitoring_interval}s)")
    
    def stop_monitoring(self):
        """Stop the monitoring system."""
        if not self.running:
            return
        
        self.log_info("🛑 Stopping worker pool monitoring...")
        self.running = False
        self._shutdown_event.set()
        
        # Wait for monitoring thread to finish
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5.0)
        
        self.log_info("✅ Worker pool monitoring stopped")
    
    def _monitoring_loop(self):
        """Main monitoring loop."""
        while self.running and not self._shutdown_event.is_set():
            try:
                # Collect metrics
                self._collect_metrics()
                
                # Check for alerts
                self._check_alerts()
                
                # Cleanup old metrics
                self._cleanup_old_metrics()
                
                # Sleep until next collection
                time.sleep(self.monitoring_interval)
                
            except Exception as e:
                self.log_error(f"Monitoring loop error: {e}")
                time.sleep(1.0)
    
    def _collect_metrics(self):
        """Collect metrics from all worker pools."""
        try:
            # Get worker pool statistics
            all_stats = self.manager.get_all_stats()
            health_status = self.manager.health_check()
            
            # Collect metrics for each pool
            pool_metrics = []
            for pool_name, pool_stats in all_stats.items():
                if pool_name == 'global':
                    continue
                
                pool_health = health_status.get(pool_name, False)
                pool_info = pool_stats.get('pool_stats', {})
                queue_info = pool_stats.get('queue_stats', {})
                
                # Calculate queue size
                queue_size = 0
                if isinstance(queue_info, dict):
                    queue_size = sum(queue_info.values())
                else:
                    queue_size = queue_info.get('total', 0)
                
                # Get worker count
                worker_count = 0
                pool = self.manager.get_worker_pool(pool_name)
                if pool:
                    worker_count = pool.config.max_workers
                
                # Create metrics
                metrics = WorkerPoolMetrics(
                    pool_name=pool_name,
                    timestamp=time.time(),
                    active_tasks=pool_info.get('active_tasks', 0),
                    completed_tasks=pool_info.get('completed_tasks', 0),
                    failed_tasks=pool_info.get('tasks_failed', 0),
                    queue_size=queue_size,
                    worker_count=worker_count,
                    avg_processing_time=pool_info.get('avg_processing_time', 0.0),
                    total_processing_time=pool_info.get('total_processing_time', 0.0),
                    memory_usage_mb=self._get_memory_usage(),
                    cpu_usage_percent=self._get_cpu_usage(),
                    is_healthy=pool_health,
                    error_count=pool_info.get('tasks_failed', 0)
                )
                
                pool_metrics.append(metrics)
            
            # Store metrics
            with self._lock:
                self.metrics_history.extend(pool_metrics)
                self.total_metrics_collected += len(pool_metrics)
            
            # Collect system metrics
            self._collect_system_metrics()
            
        except Exception as e:
            self.log_error(f"Error collecting metrics: {e}")
    
    def _collect_system_metrics(self):
        """Collect overall system metrics."""
        try:
            all_stats = self.manager.get_all_stats()
            health_status = self.manager.health_check()
            
            # Calculate totals
            total_active = 0
            total_completed = 0
            total_failed = 0
            total_queue = 0
            healthy_pools = 0
            
            for pool_name, pool_stats in all_stats.items():
                if pool_name == 'global':
                    continue
                
                pool_info = pool_stats.get('pool_stats', {})
                queue_info = pool_stats.get('queue_stats', {})
                
                total_active += pool_info.get('active_tasks', 0)
                total_completed += pool_info.get('completed_tasks', 0)
                total_failed += pool_info.get('tasks_failed', 0)
                
                if isinstance(queue_info, dict):
                    total_queue += sum(queue_info.values())
                else:
                    total_queue += queue_info.get('total', 0)
                
                if health_status.get(pool_name, False):
                    healthy_pools += 1
            
            # Create system metrics
            system_metrics = SystemMetrics(
                timestamp=time.time(),
                total_pools=len(all_stats) - 1,  # Exclude 'global'
                healthy_pools=healthy_pools,
                total_active_tasks=total_active,
                total_completed_tasks=total_completed,
                total_failed_tasks=total_failed,
                total_queue_size=total_queue,
                system_load=self._get_system_load(),
                memory_usage_mb=self._get_memory_usage(),
                uptime_seconds=time.time() - self.start_time
            )
            
            with self._lock:
                self.system_metrics_history.append(system_metrics)
            
        except Exception as e:
            self.log_error(f"Error collecting system metrics: {e}")
    
    def _check_alerts(self):
        """Check for alert conditions."""
        try:
            with self._lock:
                recent_metrics = self.metrics_history[-len(self.manager.worker_pools):]
            
            for metrics in recent_metrics:
                # Check queue size
                if metrics.queue_size > self.alert_thresholds['high_queue_size']:
                    self._create_alert(
                        severity='medium',
                        pool_name=metrics.pool_name,
                        message=f"High queue size: {metrics.queue_size}",
                        metric_name='queue_size',
                        metric_value=metrics.queue_size,
                        threshold=self.alert_thresholds['high_queue_size']
                    )
                
                # Check processing time
                if metrics.avg_processing_time > self.alert_thresholds['high_processing_time']:
                    self._create_alert(
                        severity='medium',
                        pool_name=metrics.pool_name,
                        message=f"High processing time: {metrics.avg_processing_time:.2f}s",
                        metric_name='avg_processing_time',
                        metric_value=metrics.avg_processing_time,
                        threshold=self.alert_thresholds['high_processing_time']
                    )
                
                # Check error rate
                total_tasks = metrics.completed_tasks + metrics.failed_tasks
                if total_tasks > 0:
                    error_rate = metrics.failed_tasks / total_tasks
                    if error_rate > self.alert_thresholds['high_error_rate']:
                        self._create_alert(
                            severity='high',
                            pool_name=metrics.pool_name,
                            message=f"High error rate: {error_rate:.2%}",
                            metric_name='error_rate',
                            metric_value=error_rate,
                            threshold=self.alert_thresholds['high_error_rate']
                        )
                
                # Check worker utilization
                if metrics.worker_count > 0:
                    utilization = metrics.active_tasks / metrics.worker_count
                    if utilization < self.alert_thresholds['low_worker_utilization']:
                        self._create_alert(
                            severity='low',
                            pool_name=metrics.pool_name,
                            message=f"Low worker utilization: {utilization:.2%}",
                            metric_name='worker_utilization',
                            metric_value=utilization,
                            threshold=self.alert_thresholds['low_worker_utilization']
                        )
                
                # Check memory usage
                if metrics.memory_usage_mb > self.alert_thresholds['high_memory_usage']:
                    self._create_alert(
                        severity='high',
                        pool_name=metrics.pool_name,
                        message=f"High memory usage: {metrics.memory_usage_mb:.1f}MB",
                        metric_name='memory_usage',
                        metric_value=metrics.memory_usage_mb,
                        threshold=self.alert_thresholds['high_memory_usage']
                    )
                
                # Check pool health
                if not metrics.is_healthy:
                    self._create_alert(
                        severity='critical',
                        pool_name=metrics.pool_name,
                        message="Worker pool is unhealthy",
                        metric_name='health_status',
                        metric_value=False,
                        threshold=True
                    )
        
        except Exception as e:
            self.log_error(f"Error checking alerts: {e}")
    
    def _create_alert(self, severity: str, pool_name: str, message: str, 
                     metric_name: str, metric_value: Any, threshold: Any):
        """Create a new alert."""
        alert_id = f"{pool_name}_{metric_name}_{int(time.time())}"
        
        # Check if similar alert already exists
        with self._lock:
            for existing_alert in self.active_alerts:
                if (existing_alert.pool_name == pool_name and 
                    existing_alert.metric_name == metric_name and 
                    not existing_alert.resolved):
                    return  # Alert already exists
        
        alert = Alert(
            id=alert_id,
            timestamp=time.time(),
            severity=severity,
            pool_name=pool_name,
            message=message,
            metric_name=metric_name,
            metric_value=metric_value,
            threshold=threshold
        )
        
        with self._lock:
            self.active_alerts.append(alert)
        
        # Notify callbacks
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                self.log_error(f"Alert callback error: {e}")
        
        self.log_warning(f"🚨 Alert [{severity.upper()}] {pool_name}: {message}")
    
    def _cleanup_old_metrics(self):
        """Cleanup old metrics to prevent memory growth."""
        cutoff_time = time.time() - (24 * 60 * 60)  # Keep 24 hours
        
        with self._lock:
            # Cleanup pool metrics
            self.metrics_history = [
                m for m in self.metrics_history 
                if m.timestamp > cutoff_time
            ]
            
            # Cleanup system metrics
            self.system_metrics_history = [
                m for m in self.system_metrics_history 
                if m.timestamp > cutoff_time
            ]
            
            # Cleanup resolved alerts
            self.active_alerts = [
                a for a in self.active_alerts 
                if not a.resolved or a.timestamp > cutoff_time
            ]
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / (1024 * 1024)
        except ImportError:
            return 0.0
        except Exception:
            return 0.0
    
    def _get_cpu_usage(self) -> float:
        """Get current CPU usage percentage."""
        try:
            import psutil
            return psutil.cpu_percent()
        except ImportError:
            return 0.0
        except Exception:
            return 0.0
    
    def _get_system_load(self) -> float:
        """Get system load average."""
        try:
            import psutil
            return psutil.getloadavg()[0]
        except ImportError:
            return 0.0
        except Exception:
            return 0.0
    
    def add_alert_callback(self, callback: Callable[[Alert], None]):
        """Add an alert callback function."""
        self.alert_callbacks.append(callback)
    
    def get_current_metrics(self) -> Dict[str, WorkerPoolMetrics]:
        """Get current metrics for all pools."""
        with self._lock:
            recent_metrics = self.metrics_history[-len(self.manager.worker_pools):]
        
        return {m.pool_name: m for m in recent_metrics}
    
    def get_system_metrics(self) -> Optional[SystemMetrics]:
        """Get current system metrics."""
        with self._lock:
            if self.system_metrics_history:
                return self.system_metrics_history[-1]
        return None
    
    def get_active_alerts(self) -> List[Alert]:
        """Get all active alerts."""
        with self._lock:
            return [a for a in self.active_alerts if not a.resolved]
    
    def resolve_alert(self, alert_id: str):
        """Resolve an alert."""
        with self._lock:
            for alert in self.active_alerts:
                if alert.id == alert_id:
                    alert.resolved = True
                    self.log_info(f"✅ Resolved alert: {alert.message}")
                    break
    
    def get_metrics_summary(self, hours: int = 1) -> Dict[str, Any]:
        """Get metrics summary for the last N hours."""
        cutoff_time = time.time() - (hours * 60 * 60)
        
        with self._lock:
            recent_metrics = [m for m in self.metrics_history if m.timestamp > cutoff_time]
            recent_system = [m for m in self.system_metrics_history if m.timestamp > cutoff_time]
        
        if not recent_metrics:
            return {}
        
        # Calculate summary statistics
        summary = {
            'time_range_hours': hours,
            'total_metrics': len(recent_metrics),
            'pools': {}
        }
        
        # Group by pool
        pools = {}
        for metrics in recent_metrics:
            if metrics.pool_name not in pools:
                pools[metrics.pool_name] = []
            pools[metrics.pool_name].append(metrics)
        
        # Calculate per-pool statistics
        for pool_name, pool_metrics in pools.items():
            if not pool_metrics:
                continue
            
            avg_active = sum(m.active_tasks for m in pool_metrics) / len(pool_metrics)
            avg_queue = sum(m.queue_size for m in pool_metrics) / len(pool_metrics)
            avg_processing_time = sum(m.avg_processing_time for m in pool_metrics) / len(pool_metrics)
            total_completed = sum(m.completed_tasks for m in pool_metrics)
            total_failed = sum(m.failed_tasks for m in pool_metrics)
            
            summary['pools'][pool_name] = {
                'avg_active_tasks': avg_active,
                'avg_queue_size': avg_queue,
                'avg_processing_time': avg_processing_time,
                'total_completed': total_completed,
                'total_failed': total_failed,
                'error_rate': total_failed / (total_completed + total_failed) if (total_completed + total_failed) > 0 else 0,
                'health_status': pool_metrics[-1].is_healthy if pool_metrics else False
            }
        
        # System-wide statistics
        if recent_system:
            latest_system = recent_system[-1]
            summary['system'] = {
                'total_pools': latest_system.total_pools,
                'healthy_pools': latest_system.healthy_pools,
                'total_active_tasks': latest_system.total_active_tasks,
                'total_queue_size': latest_system.total_queue_size,
                'system_load': latest_system.system_load,
                'memory_usage_mb': latest_system.memory_usage_mb,
                'uptime_hours': latest_system.uptime_seconds / 3600
            }
        
        return summary
    
    def export_metrics(self, filepath: str, hours: int = 24):
        """Export metrics to JSON file."""
        try:
            cutoff_time = time.time() - (hours * 60 * 60)
            
            with self._lock:
                recent_metrics = [m for m in self.metrics_history if m.timestamp > cutoff_time]
                recent_system = [m for m in self.system_metrics_history if m.timestamp > cutoff_time]
                recent_alerts = [a for a in self.active_alerts if a.timestamp > cutoff_time]
            
            export_data = {
                'export_timestamp': time.time(),
                'time_range_hours': hours,
                'pool_metrics': [asdict(m) for m in recent_metrics],
                'system_metrics': [asdict(m) for m in recent_system],
                'alerts': [asdict(a) for a in recent_alerts],
                'summary': self.get_metrics_summary(hours)
            }
            
            with open(filepath, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
            
            self.log_info(f"📊 Exported metrics to {filepath}")
            
        except Exception as e:
            self.log_error(f"Error exporting metrics: {e}")


# Global monitor instance
_global_monitor: Optional[WorkerPoolMonitor] = None


def get_worker_monitor() -> WorkerPoolMonitor:
    """Get the global worker monitor instance."""
    global _global_monitor
    if _global_monitor is None:
        _global_monitor = WorkerPoolMonitor()
    return _global_monitor


def start_monitoring(monitoring_interval: float = 5.0):
    """Start the global worker monitoring system."""
    monitor = get_worker_monitor()
    monitor.monitoring_interval = monitoring_interval
    monitor.start_monitoring()
    return monitor


def stop_monitoring():
    """Stop the global worker monitoring system."""
    global _global_monitor
    if _global_monitor:
        _global_monitor.stop_monitoring()


if __name__ == "__main__":
    # Example usage
    from worker_system_startup import initialize_worker_system
    
    # Initialize worker system
    if initialize_worker_system():
        # Start monitoring
        monitor = start_monitoring(monitoring_interval=2.0)
        
        try:
            # Add alert callback
            def alert_callback(alert):
                print(f"🚨 ALERT: {alert.message}")
            
            monitor.add_alert_callback(alert_callback)
            
            # Monitor for a while
            time.sleep(30)
            
            # Print current metrics
            metrics = monitor.get_current_metrics()
            print(f"Current metrics: {metrics}")
            
            # Print system metrics
            system_metrics = monitor.get_system_metrics()
            print(f"System metrics: {system_metrics}")
            
            # Print active alerts
            alerts = monitor.get_active_alerts()
            print(f"Active alerts: {len(alerts)}")
            
            # Export metrics
            monitor.export_metrics("worker_metrics.json", hours=1)
            
        finally:
            stop_monitoring()
            from worker_system_startup import shutdown_worker_system
            shutdown_worker_system()
    else:
        print("Failed to initialize worker system")
