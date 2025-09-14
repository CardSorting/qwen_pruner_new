#!/usr/bin/env python3
"""
Tenant Safety Manager
=====================

A comprehensive tenant safety system to prevent node crashes and resource exhaustion
in multi-tenant environments. Provides circuit breaker functionality, resource monitoring,
and emergency cleanup capabilities.

Usage:
    from tenant_safety import TenantSafetyManager
    
    safety_manager = TenantSafetyManager(logger)
    safety_manager.start_monitoring()
    
    if safety_manager.check_operation_allowed():
        safety_manager.register_operation()
        # Perform operation
        safety_manager.unregister_operation()
"""

import os
import gc
import torch
import psutil
import queue
import threading
import sys
from typing import Dict, Any


class TenantSafetyManager:
    """Tenant safety manager to prevent node crashes and resource exhaustion."""
    
    def __init__(self, logger):
        self.logger = logger
        self.resource_limits = {
            'max_memory_gb': 2.0,  # Maximum memory usage
            'max_cpu_percent': 80,  # Maximum CPU usage
            'max_disk_gb': 5.0,  # Maximum disk usage
            'max_operations': 1000,  # Maximum operations before circuit breaker
            'max_operation_time': 60,  # Maximum time per operation (seconds)
            'max_concurrent_operations': 1  # Maximum concurrent operations
        }
        self.current_usage = {
            'memory_gb': 0.0,
            'cpu_percent': 0.0,
            'disk_gb': 0.0,
            'operations_count': 0,
            'active_operations': 0
        }
        self.circuit_breaker_active = False
        self.operation_queue = queue.Queue(maxsize=1)
        self.monitoring_thread = None
        self.shutdown_event = threading.Event()
        self.tenant_id = self._get_tenant_id()
        
    def _get_tenant_id(self) -> str:
        """Get tenant ID for isolation."""
        try:
            # Try to get tenant ID from environment or system
            tenant_id = os.environ.get('TENANT_ID', 'default')
            return f"tenant_{tenant_id}"
        except Exception:
            return "tenant_unknown"
    
    def start_monitoring(self):
        """Start resource monitoring thread."""
        if self.monitoring_thread is None or not self.monitoring_thread.is_alive():
            self.monitoring_thread = threading.Thread(target=self._monitor_resources, daemon=True)
            self.monitoring_thread.start()
            self.logger.log_info(f"🛡️ Started tenant safety monitoring for {self.tenant_id}")
    
    def stop_monitoring(self):
        """Stop resource monitoring."""
        self.shutdown_event.set()
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=5)
        self.logger.log_info("🛡️ Stopped tenant safety monitoring")
    
    def _monitor_resources(self):
        """Monitor system resources continuously."""
        while not self.shutdown_event.is_set():
            try:
                # Monitor memory usage
                memory_info = psutil.virtual_memory()
                self.current_usage['memory_gb'] = memory_info.used / (1024**3)
                
                # Monitor CPU usage
                cpu_percent = psutil.cpu_percent(interval=1)
                self.current_usage['cpu_percent'] = cpu_percent
                
                # Monitor disk usage
                disk_usage = psutil.disk_usage('/')
                self.current_usage['disk_gb'] = disk_usage.used / (1024**3)
                
                # Check for resource violations
                self._check_resource_limits()
                
                # Sleep for monitoring interval
                self.shutdown_event.wait(5)  # Check every 5 seconds
                
            except Exception as e:
                self.logger.log_error(f"Resource monitoring error: {e}")
                self.shutdown_event.wait(10)  # Wait longer on error
    
    def _check_resource_limits(self):
        """Check if resource limits are exceeded."""
        violations = []
        
        if self.current_usage['memory_gb'] > self.resource_limits['max_memory_gb']:
            violations.append(f"Memory: {self.current_usage['memory_gb']:.2f}GB > {self.resource_limits['max_memory_gb']}GB")
        
        if self.current_usage['cpu_percent'] > self.resource_limits['max_cpu_percent']:
            violations.append(f"CPU: {self.current_usage['cpu_percent']:.1f}% > {self.resource_limits['max_cpu_percent']}%")
        
        if self.current_usage['disk_gb'] > self.resource_limits['max_disk_gb']:
            violations.append(f"Disk: {self.current_usage['disk_gb']:.2f}GB > {self.resource_limits['max_disk_gb']}GB")
        
        if violations:
            self.logger.log_warning(f"🚨 Resource limit violations: {', '.join(violations)}")
            self._activate_circuit_breaker()
    
    def _activate_circuit_breaker(self):
        """Activate circuit breaker to prevent node crash."""
        if not self.circuit_breaker_active:
            self.circuit_breaker_active = True
            self.logger.log_error(f"🚨 CIRCUIT BREAKER ACTIVATED for {self.tenant_id} - Preventing node crash!")
            
            # Force emergency cleanup
            self._emergency_cleanup()
            
            # Set resource limits to minimal
            self.resource_limits['max_memory_gb'] = 0.5
            self.resource_limits['max_cpu_percent'] = 50
            self.resource_limits['max_operations'] = 10
    
    def _emergency_cleanup(self):
        """Emergency cleanup to prevent node crash."""
        self.logger.log_warning("🚨 EMERGENCY CLEANUP - Preventing node crash!")
        
        try:
            # Force garbage collection
            for _ in range(10):
                gc.collect()
            
            # Clear CUDA cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Clear Python caches
            modules_to_clear = [name for name in list(sys.modules.keys()) 
                              if 'torch' in name or 'cuda' in name]
            for module_name in modules_to_clear:
                try:
                    del sys.modules[module_name]
                except Exception:
                    pass
            
        except Exception as e:
            self.logger.log_error(f"Emergency cleanup error: {e}")
    
    def check_operation_allowed(self) -> bool:
        """Check if operation is allowed under current resource constraints."""
        if self.circuit_breaker_active:
            self.logger.log_warning("🚨 Circuit breaker active - operation blocked")
            return False
        
        if self.current_usage['active_operations'] >= self.resource_limits['max_concurrent_operations']:
            self.logger.log_warning("🚨 Too many concurrent operations - operation blocked")
            return False
        
        if self.current_usage['operations_count'] >= self.resource_limits['max_operations']:
            self.logger.log_warning("🚨 Maximum operations reached - operation blocked")
            return False
        
        return True
    
    def register_operation(self):
        """Register a new operation."""
        self.current_usage['operations_count'] += 1
        self.current_usage['active_operations'] += 1
    
    def unregister_operation(self):
        """Unregister a completed operation."""
        self.current_usage['active_operations'] = max(0, self.current_usage['active_operations'] - 1)
    
    def set_resource_limits(self, limits: Dict[str, Any]):
        """Set custom resource limits."""
        self.resource_limits.update(limits)
        self.logger.log_info(f"🛡️ Updated resource limits: {limits}")
    
    def get_resource_status(self) -> Dict[str, Any]:
        """Get current resource status."""
        return {
            'tenant_id': self.tenant_id,
            'current_usage': self.current_usage.copy(),
            'resource_limits': self.resource_limits.copy(),
            'circuit_breaker_active': self.circuit_breaker_active
        }
