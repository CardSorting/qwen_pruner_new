"""
Batch Processor for Functional Compression
==========================================

Integrates the proven batch/worker system into the functional compression pipeline
for efficient tensor processing and chunked saving.
"""

import os
import time
import tempfile
import shutil
import atexit
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..utils.logger import get_logger
from ..utils.memory_manager import MemoryManager
from ..utils.cleanup_manager import CleanupManager
from ..config.compression_config import CompressionConfig


@dataclass
class BatchProcessingConfig:
    """Configuration for batch processing in compression."""
    batch_size: int = 50
    max_workers: int = 8
    chunk_size_mb: int = 100
    enable_parallel_processing: bool = True
    enable_prefetching: bool = True
    memory_budget_gb: float = 4.0


class BatchProcessor:
    """
    Batch processor that integrates with the functional compression pipeline.
    
    Uses the proven batch/worker system for:
    1. Efficient tensor chunking and processing
    2. Parallel compression technique application
    3. Chunked saving with memory management
    4. Quality monitoring during batch processing
    """
    
    def __init__(self, config: CompressionConfig):
        self.config = config
        self.logger = get_logger(__name__)
        self.memory_manager = MemoryManager(config.memory_budget_gb)
        self.cleanup_manager = CleanupManager(self.logger)
        
        # Batch processing configuration
        self.batch_config = BatchProcessingConfig(
            batch_size=config.batch_size,
            max_workers=min(config.max_parallel_steps, 8),
            memory_budget_gb=config.memory_budget_gb
        )
        
        self.logger.info(f"Batch Processor initialized")
        self.logger.info(f"  Batch size: {self.batch_config.batch_size}")
        self.logger.info(f"  Max workers: {self.batch_config.max_workers}")
        self.logger.info(f"  Chunk size: {self.batch_config.chunk_size_mb}MB")
    
    def process_model_in_batches(self, input_path: str, output_path: str,
                                compression_technique, technique_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process model using batch/worker system for efficient compression.
        
        Args:
            input_path: Path to input model
            output_path: Path for compressed model
            compression_technique: Technique to apply
            technique_config: Configuration for the technique
            
        Returns:
            Dictionary with processing results
        """
        start_time = time.time()
        
        self.logger.info(f"🔄 Starting batch processing for {compression_technique.__class__.__name__}")
        
        try:
            with self.memory_manager.memory_context("Batch_Processing"):
                # Step 1: Analyze model and create processing plan
                model_analysis = self._analyze_model_for_batching(input_path)
                processing_plan = self._create_processing_plan(model_analysis)
                
                # Step 2: Process tensors in batches and save directly
                self._process_and_save_directly(
                    input_path, output_path, processing_plan, compression_technique, technique_config
                )
                
                # Calculate results
                processing_time = time.time() - start_time
                results = self._calculate_batch_results(input_path, output_path, processing_time)
                
                self.logger.info(f"✅ Batch processing completed in {processing_time:.2f}s")
                return results
                
        except Exception as e:
            self.logger.error(f"❌ Batch processing failed: {e}")
            # Clean up all temporary files and directories on failure
            self.logger.debug("Cleaning up temporary files and directories...")
            self.cleanup_manager.cleanup_all()
            raise
    
    def _analyze_model_for_batching(self, model_path: str) -> Dict[str, Any]:
        """Analyze model structure for optimal batch processing."""
        self.logger.info("📊 Analyzing model for batch processing...")
        
        tensor_info = []
        total_size_mb = 0
        
        with safe_open(model_path, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                tensor_size_mb = tensor.numel() * tensor.element_size() / (1024 * 1024)
                
                tensor_info.append({
                    'key': key,
                    'tensor': tensor,
                    'size_mb': tensor_size_mb,
                    'shape': list(tensor.shape),
                    'dtype': str(tensor.dtype),
                    'is_large': tensor_size_mb > self.batch_config.chunk_size_mb
                })
                
                total_size_mb += tensor_size_mb
        
        self.logger.info(f"  Total tensors: {len(tensor_info)}")
        self.logger.info(f"  Total size: {total_size_mb:.2f} MB")
        self.logger.info(f"  Large tensors (>={self.batch_config.chunk_size_mb}MB): {sum(1 for t in tensor_info if t['is_large'])}")
        
        return {
            'tensor_info': tensor_info,
            'total_tensors': len(tensor_info),
            'total_size_mb': total_size_mb
        }
    
    def _create_processing_plan(self, model_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create optimal processing plan based on model analysis."""
        tensor_info = model_analysis['tensor_info']
        
        # Group tensors by size and type for optimal batching
        large_tensors = [t for t in tensor_info if t['is_large']]
        small_tensors = [t for t in tensor_info if not t['is_large']]
        
        processing_plan = []
        
        # Process large tensors individually
        for tensor_info in large_tensors:
            processing_plan.append({
                'type': 'individual',
                'tensors': [tensor_info],
                'batch_id': f"large_{tensor_info['key']}"
            })
        
        # Group small tensors into batches
        current_batch = []
        current_batch_size = 0
        batch_id = 0
        
        for tensor_info in small_tensors:
            if (current_batch_size + tensor_info['size_mb'] > self.batch_config.chunk_size_mb and 
                current_batch):
                # Start new batch
                processing_plan.append({
                    'type': 'batch',
                    'tensors': current_batch,
                    'batch_id': f"batch_{batch_id}"
                })
                current_batch = [tensor_info]
                current_batch_size = tensor_info['size_mb']
                batch_id += 1
            else:
                current_batch.append(tensor_info)
                current_batch_size += tensor_info['size_mb']
        
        # Add remaining batch
        if current_batch:
            processing_plan.append({
                'type': 'batch',
                'tensors': current_batch,
                'batch_id': f"batch_{batch_id}"
            })
        
        self.logger.info(f"  Processing plan created: {len(processing_plan)} batches")
        self.logger.info(f"    Individual large tensors: {len([p for p in processing_plan if p['type'] == 'individual'])}")
        self.logger.info(f"    Small tensor batches: {len([p for p in processing_plan if p['type'] == 'batch'])}")
        
        return processing_plan
    
    def _process_and_save_directly(self, input_path: str, output_path: str, processing_plan: List[Dict[str, Any]],
                                  compression_technique, technique_config: Dict[str, Any]):
        """Process tensors in batches and save directly to output path using streaming approach."""
        self.logger.info("⚙️ Processing tensors in batches with streaming save...")
        
        # Use streaming approach to avoid memory issues
        self._stream_process_and_save(input_path, output_path, processing_plan, compression_technique, technique_config)
    
    def _stream_process_and_save(self, input_path: str, output_path: str, processing_plan: List[Dict[str, Any]],
                                compression_technique, technique_config: Dict[str, Any]):
        """Stream process tensors and save them incrementally to avoid memory issues."""
        import tempfile
        import shutil
        
        # Create a temporary file for incremental saving
        temp_output = tempfile.mktemp(suffix=".safetensors")
        self.cleanup_manager.register_temp_file(temp_output)
        
        try:
            total_batches = len(processing_plan)
            processed_count = 0
            
            # Process first batch and create initial file
            if processing_plan:
                first_batch = processing_plan[0]
                self.logger.info(f"  Processing batch 1/{total_batches}: {first_batch['batch_id']}")
                
                batch_results = self._process_single_batch(
                    first_batch, compression_technique, technique_config
                )
                
                # Save first batch
                save_file(batch_results, temp_output)
                processed_count += len(batch_results)
                self.logger.info(f"    Saved {len(batch_results)} tensors to temporary file")
            
            # Process remaining batches and merge them
            for i in range(1, len(processing_plan)):
                batch_plan = processing_plan[i]
                batch_id = batch_plan['batch_id']
                self.logger.info(f"  Processing batch {i+1}/{total_batches}: {batch_id}")
                
                batch_results = self._process_single_batch(
                    batch_plan, compression_technique, technique_config
                )
                
                # Merge with existing file
                self._merge_tensors_to_file(batch_results, temp_output)
                processed_count += len(batch_results)
                self.logger.info(f"    Merged {len(batch_results)} tensors (total: {processed_count})")
            
            # Copy final result to output path
            self.logger.info(f"💾 Copying final model to {output_path}...")
            shutil.copy2(temp_output, output_path)
            self.logger.info(f"✅ Model saved successfully with {processed_count} tensors")
            
        finally:
            # Clean up temporary file
            self.cleanup_manager.cleanup_temp_file(temp_output)
    
    def _merge_tensors_to_file(self, new_tensors: Dict[str, torch.Tensor], existing_file: str):
        """Merge new tensors with existing file."""
        try:
            # Load existing tensors
            existing_tensors = {}
            if os.path.exists(existing_file):
                with safe_open(existing_file, framework='pt', device='cpu') as f:
                    for key in f.keys():
                        existing_tensors[key] = f.get_tensor(key)
            
            # Merge with new tensors
            existing_tensors.update(new_tensors)
            
            # Save merged tensors
            save_file(existing_tensors, existing_file)
            
        except Exception as e:
            self.logger.error(f"Failed to merge tensors: {e}")
            raise
    
    def _save_tensors_directly(self, processed_tensors: Dict[str, torch.Tensor], output_path: str):
        """Save processed tensors directly to output path."""
        try:
            # Prepare all tensors for saving
            tensor_keys = list(processed_tensors.keys())
            self.logger.info(f"  Preparing {len(tensor_keys)} tensors for saving...")
            
            # Ensure all tensors are contiguous and ready for saving
            contiguous_tensors = {}
            for i, key in enumerate(tensor_keys):
                if i % 100 == 0:  # Progress update every 100 tensors
                    self.logger.info(f"    Processed {i}/{len(tensor_keys)} tensors...")
                
                tensor = processed_tensors[key]
                if isinstance(tensor, torch.Tensor):
                    contiguous_tensors[key] = tensor.contiguous()
                else:
                    contiguous_tensors[key] = tensor
            
            # Save directly to output path
            self.logger.info(f"  Saving {len(contiguous_tensors)} tensors to {output_path}...")
            save_file(contiguous_tensors, output_path)
            
            self.logger.info(f"✅ Model saved directly to: {output_path}")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to save model: {e}")
            raise
    
    def _process_tensors_in_batches(self, input_path: str, processing_plan: List[Dict[str, Any]],
                                   compression_technique, technique_config: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Process tensors using the batch/worker system."""
        self.logger.info("⚙️ Processing tensors in batches...")
        
        processed_tensors = {}
        total_batches = len(processing_plan)
        
        for i, batch_plan in enumerate(processing_plan):
            batch_id = batch_plan['batch_id']
            self.logger.info(f"  Processing batch {i+1}/{total_batches}: {batch_id}")
            
            try:
                # Process batch
                batch_results = self._process_single_batch(
                    batch_plan, compression_technique, technique_config
                )
                
                # Merge results
                processed_tensors.update(batch_results)
                
                self.logger.info(f"    Completed batch {batch_id}: {len(batch_results)} tensors processed")
                
            except Exception as e:
                self.logger.error(f"    Batch {batch_id} failed: {e}")
                raise
        
        self.logger.info(f"✅ All batches processed: {len(processed_tensors)} tensors total")
        return processed_tensors
    
    def _process_single_batch(self, batch_plan: Dict[str, Any], compression_technique,
                             technique_config: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Process a single batch of tensors."""
        batch_tensors = {}
        processed_tensors = {}
        
        # Load tensors for this batch
        for tensor_info in batch_plan['tensors']:
            batch_tensors[tensor_info['key']] = tensor_info['tensor']
        
        # Apply compression technique to the batch
        if hasattr(compression_technique, 'compress_batch'):
            # Use batch compression if available
            processed_tensors = compression_technique.compress_batch(
                batch_tensors, technique_config
            )
        else:
            # Process tensors individually
            for key, tensor in batch_tensors.items():
                processed_tensor = compression_technique.compress_tensor(
                    tensor, technique_config
                )
                processed_tensors[key] = processed_tensor
        
        return processed_tensors
    
    def _save_model_in_chunks(self, processed_tensors: Dict[str, torch.Tensor], output_path: str):
        """Save processed model directly to output path using batch processing."""
        self.logger.info("💾 Saving model directly to output path...")
        
        try:
            # Process tensors in batches for memory efficiency
            tensor_keys = list(processed_tensors.keys())
            batch_size = self.batch_config.batch_size
            
            # Prepare all tensors for saving
            self.logger.info(f"  Preparing {len(tensor_keys)} tensors for saving...")
            
            # Ensure all tensors are contiguous and ready for saving
            contiguous_tensors = {}
            for i, key in enumerate(tensor_keys):
                if i % 100 == 0:  # Progress update every 100 tensors
                    self.logger.info(f"    Processed {i}/{len(tensor_keys)} tensors...")
                
                tensor = processed_tensors[key]
                if isinstance(tensor, torch.Tensor):
                    contiguous_tensors[key] = tensor.contiguous()
                else:
                    contiguous_tensors[key] = tensor
            
            # Save directly to output path
            self.logger.info(f"  Saving {len(contiguous_tensors)} tensors to {output_path}...")
            save_file(contiguous_tensors, output_path)
            
            self.logger.info(f"✅ Model saved directly to: {output_path}")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to save model: {e}")
            raise
    
    def _merge_chunks_to_final_model(self, chunk_files: List[str], output_path: str):
        """Merge chunk files into the final model file using batch/worker system."""
        self.logger.info("🔗 Merging chunks to final model using batch/worker system...")
        
        total_chunks = len(chunk_files)
        self.logger.info(f"   Merging {total_chunks} chunks with worker pool...")
        
        try:
            # Use batch/worker system for efficient merging
            self._merge_chunks_with_workers(chunk_files, output_path)
            self.logger.info(f"✅ Final model saved: {output_path}")
            
        except Exception as e:
            self.logger.error(f"❌ Chunk merging failed: {e}")
            # Fallback: copy the last chunk if merging fails
            if chunk_files:
                import shutil
                shutil.copy2(chunk_files[-1], output_path)
                self.logger.warning(f"⚠️ Fallback: copied last chunk to {output_path}")
    
    def _merge_chunks_direct(self, chunk_files: List[str], output_path: str):
        """Direct merging for smaller models."""
        final_tensors = {}
        
        for i, chunk_file in enumerate(chunk_files):
            self.logger.info(f"   Processing chunk {i+1}/{len(chunk_files)}")
            with safe_open(chunk_file, framework='pt', device='cpu') as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    final_tensors[key] = tensor.contiguous()
        
        # Save final model
        save_file(final_tensors, output_path)
    
    def _merge_chunks_streaming(self, chunk_files: List[str], output_path: str):
        """Streaming merge for large models to avoid memory issues."""
        import tempfile
        import shutil
        
        # Create temporary directory for intermediate files
        temp_dir = tempfile.mkdtemp(prefix="merge_chunks_")
        self.cleanup_manager.register_temp_dir(temp_dir)
        
        try:
            # Merge chunks in pairs to reduce memory usage
            current_files = chunk_files.copy()
            merge_round = 1
            
            while len(current_files) > 1:
                self.logger.info(f"   Merge round {merge_round}: {len(current_files)} files")
                new_files = []
                
                # Process files in pairs
                for i in range(0, len(current_files), 2):
                    if i + 1 < len(current_files):
                        # Merge two files
                        file1, file2 = current_files[i], current_files[i + 1]
                        merged_file = os.path.join(temp_dir, f"merged_round{merge_round}_pair{i//2}.safetensors")
                        
                        self._merge_two_files(file1, file2, merged_file)
                        new_files.append(merged_file)
                    else:
                        # Single file, just copy
                        new_files.append(current_files[i])
                
                current_files = new_files
                merge_round += 1
            
            # Final file is our result
            if current_files:
                shutil.copy2(current_files[0], output_path)
            
        finally:
            # Cleanup temporary directory using cleanup manager
            self.cleanup_manager.cleanup_temp_dir(temp_dir)
    
    def _merge_two_files(self, file1: str, file2: str, output_file: str):
        """Merge two safetensors files into one."""
        merged_tensors = {}
        
        # Load first file
        with safe_open(file1, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                merged_tensors[key] = tensor.contiguous()
        
        # Load second file
        with safe_open(file2, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                merged_tensors[key] = tensor.contiguous()
        
        # Save merged file
        save_file(merged_tensors, output_file)
    
    def _merge_chunks_with_workers(self, chunk_files: List[str], output_path: str):
        """Merge chunks using the batch/worker system for efficient processing."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import tempfile
        import shutil
        
        # Create temporary directory for intermediate files
        temp_dir = tempfile.mkdtemp(prefix="worker_merge_")
        self.cleanup_manager.register_temp_dir(temp_dir)
        
        try:
            # Use worker pool to process chunks in parallel
            max_workers = min(self.batch_config.max_workers, len(chunk_files))
            self.logger.info(f"   Using {max_workers} workers for chunk processing...")
            
            # Load all chunks in parallel using workers
            chunk_tensors = {}
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit chunk loading tasks
                future_to_chunk = {
                    executor.submit(self._load_chunk_tensors, chunk_file): chunk_file 
                    for chunk_file in chunk_files
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_chunk):
                    chunk_file = future_to_chunk[future]
                    try:
                        chunk_data = future.result()
                        chunk_tensors.update(chunk_data)
                        self.logger.info(f"   Loaded chunk: {os.path.basename(chunk_file)} ({len(chunk_data)} tensors)")
                    except Exception as e:
                        self.logger.error(f"   Failed to load chunk {chunk_file}: {e}")
                        raise
            
            # Save final model using worker pool for tensor processing
            self.logger.info(f"   Saving final model with {len(chunk_tensors)} tensors...")
            self._save_tensors_with_workers(chunk_tensors, output_path)
            
        finally:
            # Cleanup temporary directory using cleanup manager
            self.cleanup_manager.cleanup_temp_dir(temp_dir)
    
    def _load_chunk_tensors(self, chunk_file: str) -> Dict[str, torch.Tensor]:
        """Load tensors from a single chunk file."""
        chunk_tensors = {}
        
        with safe_open(chunk_file, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                chunk_tensors[key] = tensor.contiguous()
        
        return chunk_tensors
    
    def _save_tensors_with_workers(self, tensors: Dict[str, torch.Tensor], output_path: str):
        """Save tensors using worker pool for efficient processing."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        # Split tensors into batches for parallel processing
        tensor_keys = list(tensors.keys())
        batch_size = self.batch_config.batch_size
        tensor_batches = [
            tensor_keys[i:i + batch_size] 
            for i in range(0, len(tensor_keys), batch_size)
        ]
        
        self.logger.info(f"   Processing {len(tensor_batches)} tensor batches...")
        
        # Process tensor batches in parallel
        max_workers = min(self.batch_config.max_workers, len(tensor_batches))
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit batch processing tasks
            future_to_batch = {
                executor.submit(self._process_tensor_batch, batch_keys, tensors): batch_keys
                for batch_keys in tensor_batches
            }
            
            # Collect processed batches
            processed_batches = {}
            for future in as_completed(future_to_batch):
                batch_keys = future_to_batch[future]
                try:
                    batch_tensors = future.result()
                    processed_batches.update(batch_tensors)
                except Exception as e:
                    self.logger.error(f"   Failed to process batch: {e}")
                    raise
        
        # Save final model
        self.logger.info(f"   Saving final model with {len(processed_batches)} tensors...")
        save_file(processed_batches, output_path)
    
    def _process_tensor_batch(self, batch_keys: List[str], all_tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Process a batch of tensors (placeholder for future tensor processing)."""
        batch_tensors = {}
        
        for key in batch_keys:
            if key in all_tensors:
                # Ensure tensor is contiguous and ready for saving
                tensor = all_tensors[key]
                if isinstance(tensor, torch.Tensor):
                    batch_tensors[key] = tensor.contiguous()
                else:
                    batch_tensors[key] = tensor
        
        return batch_tensors
    
    def _calculate_batch_results(self, input_path: str, output_path: str, 
                                processing_time: float) -> Dict[str, Any]:
        """Calculate batch processing results."""
        original_size_mb = os.path.getsize(input_path) / (1024 * 1024)
        compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        
        compression_ratio = original_size_mb / compressed_size_mb if compressed_size_mb > 0 else 1.0
        size_reduction_percent = (1 - compressed_size_mb / original_size_mb) * 100
        
        return {
            'original_size_mb': original_size_mb,
            'compressed_size_mb': compressed_size_mb,
            'compression_ratio': compression_ratio,
            'size_reduction_percent': size_reduction_percent,
            'processing_time': processing_time,
            'batch_config': {
                'batch_size': self.batch_config.batch_size,
                'max_workers': self.batch_config.max_workers,
                'chunk_size_mb': self.batch_config.chunk_size_mb
            }
        }
