"""
Cleanup Manager Utility
=======================

Provides comprehensive cleanup functionality for temporary directories and files
in the functional compression pipeline. Ensures proper cleanup on failures and
prevents accumulation of temporary files.
"""

import os
import shutil
import atexit
import tempfile
from typing import List, Set
from pathlib import Path

from .logger import get_logger


class CleanupManager:
    """Manages cleanup of temporary directories and files."""
    
    def __init__(self, logger=None):
        self.logger = logger or get_logger(__name__)
        self.temp_dirs: Set[str] = set()
        self.temp_files: Set[str] = set()
        self.functional_compression_dir = "/Users/bozoegg/Desktop/qwen_pruner_new/functional_compression"
        
        # Register cleanup on exit
        atexit.register(self.cleanup_all)
    
    def register_temp_dir(self, temp_dir: str):
        """Register a temporary directory for cleanup."""
        if temp_dir not in self.temp_dirs:
            self.temp_dirs.add(temp_dir)
            self.logger.debug(f"Registered temp directory for cleanup: {temp_dir}")
    
    def register_temp_file(self, temp_file: str):
        """Register a temporary file for cleanup."""
        if temp_file not in self.temp_files:
            self.temp_files.add(temp_file)
            self.logger.debug(f"Registered temp file for cleanup: {temp_file}")
    
    def cleanup_temp_dir(self, temp_dir: str):
        """Clean up a specific temporary directory."""
        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
                self.logger.debug(f"Cleaned up temp directory: {temp_dir}")
                self.temp_dirs.discard(temp_dir)
        except Exception as e:
            self.logger.warning(f"Failed to cleanup temp directory {temp_dir}: {e}")
    
    def cleanup_temp_file(self, temp_file: str):
        """Clean up a specific temporary file."""
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
                self.logger.debug(f"Cleaned up temp file: {temp_file}")
                self.temp_files.discard(temp_file)
        except Exception as e:
            self.logger.warning(f"Failed to cleanup temp file {temp_file}: {e}")
    
    def cleanup_all(self):
        """Clean up all registered temporary directories and files."""
        # Clean up directories
        for temp_dir in list(self.temp_dirs):
            self.cleanup_temp_dir(temp_dir)
        
        # Clean up files
        for temp_file in list(self.temp_files):
            self.cleanup_temp_file(temp_file)
        
        # Clean up functional_compression temp directories
        self._cleanup_functional_compression_temp_dirs()
    
    def _cleanup_functional_compression_temp_dirs(self):
        """Clean up any temporary directories in the functional_compression folder."""
        try:
            if os.path.exists(self.functional_compression_dir):
                for item in os.listdir(self.functional_compression_dir):
                    item_path = os.path.join(self.functional_compression_dir, item)
                    
                    # Check for temporary directories (common patterns)
                    if (os.path.isdir(item_path) and 
                        (item.startswith("compression_chunks_") or 
                         item.startswith("merge_chunks_") or 
                         item.startswith("worker_merge_") or
                         item.startswith("compression_step_") or
                         item.startswith("tmp") or
                         item.startswith("temp"))):
                        
                        try:
                            shutil.rmtree(item_path)
                            self.logger.debug(f"Cleaned up functional_compression temp dir: {item_path}")
                        except Exception as e:
                            self.logger.warning(f"Failed to cleanup functional_compression temp dir {item_path}: {e}")
                    
                    # Check for temporary files
                    elif (os.path.isfile(item_path) and 
                          (item.startswith("tmp") or 
                           item.startswith("temp") or
                           item.endswith(".tmp"))):
                        
                        try:
                            os.remove(item_path)
                            self.logger.debug(f"Cleaned up functional_compression temp file: {item_path}")
                        except Exception as e:
                            self.logger.warning(f"Failed to cleanup functional_compression temp file {item_path}: {e}")
                            
        except Exception as e:
            self.logger.warning(f"Failed to cleanup functional_compression temp directories: {e}")
    
    def force_cleanup_functional_compression(self):
        """Force cleanup of all temporary files in functional_compression directory."""
        self.logger.info("🧹 Force cleaning functional_compression directory...")
        self._cleanup_functional_compression_temp_dirs()
    
    def get_temp_dir_count(self) -> int:
        """Get the number of registered temporary directories."""
        return len(self.temp_dirs)
    
    def get_temp_file_count(self) -> int:
        """Get the number of registered temporary files."""
        return len(self.temp_files)
    
    def list_registered_items(self) -> dict:
        """List all registered temporary directories and files."""
        return {
            'temp_dirs': list(self.temp_dirs),
            'temp_files': list(self.temp_files)
        }


def create_cleanup_manager(logger=None) -> CleanupManager:
    """Create a new CleanupManager instance."""
    return CleanupManager(logger)


def cleanup_on_failure(func):
    """Decorator to ensure cleanup on function failure."""
    def wrapper(*args, **kwargs):
        cleanup_manager = None
        
        # Try to find cleanup manager in args or kwargs
        for arg in args:
            if hasattr(arg, 'cleanup_manager'):
                cleanup_manager = arg.cleanup_manager
                break
        
        if not cleanup_manager:
            cleanup_manager = create_cleanup_manager()
        
        try:
            return func(*args, **kwargs)
        except Exception as e:
            cleanup_manager.logger.error(f"Function {func.__name__} failed, cleaning up...")
            cleanup_manager.cleanup_all()
            raise
    
    return wrapper


def safe_temp_dir(prefix: str = "temp_", cleanup_manager: CleanupManager = None) -> str:
    """Create a temporary directory that's automatically registered for cleanup."""
    temp_dir = tempfile.mkdtemp(prefix=prefix)
    
    if cleanup_manager:
        cleanup_manager.register_temp_dir(temp_dir)
    
    return temp_dir


def safe_temp_file(prefix: str = "temp_", suffix: str = ".tmp", cleanup_manager: CleanupManager = None) -> str:
    """Create a temporary file that's automatically registered for cleanup."""
    temp_file = tempfile.mktemp(prefix=prefix, suffix=suffix)
    
    if cleanup_manager:
        cleanup_manager.register_temp_file(temp_file)
    
    return temp_file
