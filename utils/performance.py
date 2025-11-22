#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Performance optimization utilities for facial emotion recognition.
Includes FPS optimization, frame skipping, multi-threading, GPU acceleration, and memory optimization.
"""

import cv2
import numpy as np
import tensorflow as tf
from threading import Thread, Lock
from queue import Queue, Empty
import time
from collections import deque
from functools import lru_cache
import gc


class FrameSkipper:
    """
    Intelligent frame skipping for better real-time performance.
    Dynamically adjusts frame skip rate based on processing speed.
    """

    def __init__(self, target_fps=30, min_skip=0, max_skip=5):
        """
        Initialize frame skipper.

        Args:
            target_fps: Target frames per second to achieve
            min_skip: Minimum frames to skip
            max_skip: Maximum frames to skip
        """
        self.target_fps = target_fps
        self.min_skip = min_skip
        self.max_skip = max_skip
        self.current_skip = min_skip
        self.frame_count = 0
        self.fps_history = deque(maxlen=30)
        self.last_adjustment_time = time.time()

    def should_process(self, current_fps=None):
        """
        Determine if current frame should be processed.

        Args:
            current_fps: Current FPS (optional, for adaptive skipping)

        Returns:
            Boolean indicating if frame should be processed
        """
        self.frame_count += 1

        # Adaptive frame skipping based on current FPS
        if current_fps is not None:
            self.fps_history.append(current_fps)

            # Adjust skip rate every second
            if time.time() - self.last_adjustment_time > 1.0:
                avg_fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0

                if avg_fps < self.target_fps * 0.8:  # Too slow, skip more
                    self.current_skip = min(self.current_skip + 1, self.max_skip)
                elif avg_fps > self.target_fps * 1.2:  # Too fast, skip less
                    self.current_skip = max(self.current_skip - 1, self.min_skip)

                self.last_adjustment_time = time.time()

        # Process frame if it's not being skipped
        return (self.frame_count - 1) % (self.current_skip + 1) == 0

    def reset(self):
        """Reset frame counter."""
        self.frame_count = 0


class VideoStreamThreaded:
    """
    Threaded video stream for improved frame capture performance.
    Runs frame capture in a separate thread to avoid blocking.
    """

    def __init__(self, src=0, queue_size=128):
        """
        Initialize threaded video stream.

        Args:
            src: Video source (camera index or video file path)
            queue_size: Maximum size of frame queue
        """
        self.stream = cv2.VideoCapture(src)
        self.stopped = False
        self.queue = Queue(maxsize=queue_size)
        self.lock = Lock()

        # Get video properties
        self.fps = self.stream.get(cv2.CAP_PROP_FPS)
        self.width = int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def start(self):
        """Start the thread to read frames from video stream."""
        Thread(target=self._update, daemon=True).start()
        return self

    def _update(self):
        """Continuously read frames from video stream."""
        while not self.stopped:
            if not self.queue.full():
                ret, frame = self.stream.read()

                if not ret:
                    self.stop()
                    return

                # Clear queue if it's getting too full (keep only latest frame)
                if self.queue.qsize() > self.queue.maxsize * 0.8:
                    try:
                        while self.queue.qsize() > 1:
                            self.queue.get_nowait()
                    except Empty:
                        pass

                self.queue.put(frame)
            else:
                time.sleep(0.001)  # Small sleep to prevent CPU spinning

    def read(self):
        """
        Read the next frame from the queue.

        Returns:
            Tuple of (success, frame)
        """
        if self.queue.empty():
            return False, None

        return True, self.queue.get()

    def more(self):
        """Check if there are more frames to read."""
        return self.queue.qsize() > 0

    def stop(self):
        """Stop the thread and release resources."""
        self.stopped = True
        self.stream.release()

    def release(self):
        """Release video capture resources."""
        self.stop()


class FaceProcessorThreadPool:
    """
    Thread pool for parallel face processing.
    Processes multiple faces in parallel for improved performance.
    """

    def __init__(self, num_threads=4):
        """
        Initialize thread pool for face processing.

        Args:
            num_threads: Number of worker threads
        """
        self.num_threads = num_threads
        self.input_queue = Queue()
        self.output_queue = Queue()
        self.threads = []
        self.stopped = False
        self.lock = Lock()

    def start(self, process_func):
        """
        Start worker threads.

        Args:
            process_func: Function to process face (takes face_roi, returns result)
        """
        for i in range(self.num_threads):
            t = Thread(target=self._worker, args=(process_func,), daemon=True)
            t.start()
            self.threads.append(t)
        return self

    def _worker(self, process_func):
        """Worker thread that processes faces from the queue."""
        while not self.stopped:
            try:
                # Get face data from queue
                face_data = self.input_queue.get(timeout=0.1)

                if face_data is None:  # Poison pill to stop thread
                    break

                face_id, face_roi = face_data

                # Process the face
                result = process_func(face_roi)

                # Put result in output queue
                self.output_queue.put((face_id, result))

            except Empty:
                continue
            except Exception as e:
                print(f"Error in worker thread: {e}")

    def submit(self, face_id, face_roi):
        """
        Submit a face for processing.

        Args:
            face_id: Unique identifier for the face
            face_roi: Face region of interest
        """
        self.input_queue.put((face_id, face_roi))

    def get_result(self, timeout=0.1):
        """
        Get a processed result.

        Args:
            timeout: Maximum time to wait for result

        Returns:
            Tuple of (face_id, result) or None if no result available
        """
        try:
            return self.output_queue.get(timeout=timeout)
        except Empty:
            return None

    def stop(self):
        """Stop all worker threads."""
        self.stopped = True

        # Send poison pills to stop threads
        for _ in range(self.num_threads):
            self.input_queue.put(None)

        # Wait for threads to finish
        for t in self.threads:
            t.join(timeout=1.0)


class GPUOptimizer:
    """
    GPU acceleration optimization for TensorFlow.
    Configures optimal GPU settings for inference.
    """

    @staticmethod
    def setup_gpu(memory_limit=None, allow_growth=True):
        """
        Setup GPU configuration for optimal performance.

        Args:
            memory_limit: Maximum GPU memory to use (in MB), None for no limit
            allow_growth: Whether to allow dynamic memory growth

        Returns:
            Boolean indicating if GPU is available and configured
        """
        gpus = tf.config.list_physical_devices('GPU')

        if not gpus:
            print("No GPU available. Using CPU.")
            return False

        try:
            for gpu in gpus:
                if allow_growth:
                    # Allow dynamic memory growth
                    tf.config.experimental.set_memory_growth(gpu, True)

                if memory_limit:
                    # Set memory limit
                    tf.config.set_logical_device_configuration(
                        gpu,
                        [tf.config.LogicalDeviceConfiguration(memory_limit=memory_limit)]
                    )

            print(f"GPU configured: {len(gpus)} GPU(s) available")
            print(f"Memory growth: {allow_growth}")
            if memory_limit:
                print(f"Memory limit: {memory_limit} MB")

            return True

        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
            return False

    @staticmethod
    def enable_mixed_precision():
        """
        Enable mixed precision training/inference for faster GPU performance.
        Uses float16 where possible for 2-3x speedup on modern GPUs.
        """
        try:
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            print("Mixed precision enabled (float16)")
            return True
        except Exception as e:
            print(f"Failed to enable mixed precision: {e}")
            return False

    @staticmethod
    def get_gpu_info():
        """
        Get GPU information.

        Returns:
            Dictionary with GPU details
        """
        gpus = tf.config.list_physical_devices('GPU')

        if not gpus:
            return {'available': False, 'count': 0}

        info = {
            'available': True,
            'count': len(gpus),
            'devices': []
        }

        for i, gpu in enumerate(gpus):
            info['devices'].append({
                'id': i,
                'name': gpu.name,
                'type': gpu.device_type
            })

        return info


class MemoryOptimizer:
    """
    Memory optimization utilities for efficient processing.
    Includes caching, garbage collection, and memory pooling.
    """

    def __init__(self, cache_size=128):
        """
        Initialize memory optimizer.

        Args:
            cache_size: Size of LRU cache for preprocessed frames
        """
        self.cache_size = cache_size
        self.frame_cache = {}
        self.cache_access_times = {}
        self.gc_threshold = 100  # Run garbage collection every N frames
        self.frame_counter = 0

    def cache_frame(self, frame_id, processed_frame):
        """
        Cache a preprocessed frame.

        Args:
            frame_id: Unique identifier for the frame
            processed_frame: Preprocessed frame data
        """
        # Remove oldest cache entry if cache is full
        if len(self.frame_cache) >= self.cache_size:
            oldest_id = min(self.cache_access_times, key=self.cache_access_times.get)
            del self.frame_cache[oldest_id]
            del self.cache_access_times[oldest_id]

        self.frame_cache[frame_id] = processed_frame
        self.cache_access_times[frame_id] = time.time()

    def get_cached_frame(self, frame_id):
        """
        Retrieve a cached frame.

        Args:
            frame_id: Unique identifier for the frame

        Returns:
            Cached frame or None if not found
        """
        if frame_id in self.frame_cache:
            self.cache_access_times[frame_id] = time.time()
            return self.frame_cache[frame_id]
        return None

    def clear_cache(self):
        """Clear all cached frames."""
        self.frame_cache.clear()
        self.cache_access_times.clear()

    def periodic_gc(self):
        """
        Perform periodic garbage collection to free memory.
        Call this every N frames to prevent memory leaks.
        """
        self.frame_counter += 1

        if self.frame_counter % self.gc_threshold == 0:
            gc.collect()
            return True
        return False

    @staticmethod
    def optimize_cv2_settings():
        """Optimize OpenCV settings for better memory usage."""
        # Disable OpenCV's internal threading (we handle threading ourselves)
        cv2.setNumThreads(0)

        # Set optimized parameters
        cv2.setUseOptimized(True)


class BatchProcessor:
    """
    Batch processing for improved inference performance.
    Accumulates multiple faces and processes them in batches.
    """

    def __init__(self, batch_size=8, timeout=0.05):
        """
        Initialize batch processor.

        Args:
            batch_size: Number of faces to accumulate before processing
            timeout: Maximum time to wait for batch to fill (seconds)
        """
        self.batch_size = batch_size
        self.timeout = timeout
        self.batch = []
        self.batch_ids = []
        self.last_process_time = time.time()

    def add(self, face_id, face_data):
        """
        Add a face to the batch.

        Args:
            face_id: Unique identifier for the face
            face_data: Preprocessed face data
        """
        self.batch.append(face_data)
        self.batch_ids.append(face_id)

    def should_process(self):
        """
        Check if batch should be processed.

        Returns:
            Boolean indicating if batch is ready to process
        """
        # Process if batch is full or timeout exceeded
        batch_full = len(self.batch) >= self.batch_size
        timeout_exceeded = (time.time() - self.last_process_time) > self.timeout

        return (batch_full or timeout_exceeded) and len(self.batch) > 0

    def get_batch(self):
        """
        Get current batch and reset.

        Returns:
            Tuple of (batch_data, batch_ids)
        """
        batch_data = np.array(self.batch) if self.batch else np.array([])
        batch_ids = self.batch_ids.copy()

        # Reset batch
        self.batch = []
        self.batch_ids = []
        self.last_process_time = time.time()

        return batch_data, batch_ids

    def clear(self):
        """Clear the current batch."""
        self.batch = []
        self.batch_ids = []
        self.last_process_time = time.time()


class FPSCounter:
    """
    Accurate FPS counter with smoothing.
    """

    def __init__(self, window_size=30):
        """
        Initialize FPS counter.

        Args:
            window_size: Number of frames to average for smoothing
        """
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
        self.last_time = time.time()
        self.fps = 0

    def tick(self):
        """
        Record a frame tick and update FPS.

        Returns:
            Current FPS
        """
        current_time = time.time()
        frame_time = current_time - self.last_time
        self.last_time = current_time

        self.frame_times.append(frame_time)

        # Calculate average FPS
        if len(self.frame_times) > 0:
            avg_frame_time = sum(self.frame_times) / len(self.frame_times)
            self.fps = 1.0 / max(avg_frame_time, 0.001)  # Avoid division by zero

        return self.fps

    def get_fps(self):
        """Get current FPS."""
        return self.fps

    def reset(self):
        """Reset FPS counter."""
        self.frame_times.clear()
        self.last_time = time.time()
        self.fps = 0


class PerformanceOptimizer:
    """
    Main performance optimizer that combines all optimization techniques.
    """

    def __init__(self, config=None):
        """
        Initialize performance optimizer with configuration.

        Args:
            config: Configuration dictionary with optimization settings
        """
        if config is None:
            config = {}

        # Frame skipping
        self.use_frame_skipping = config.get('use_frame_skipping', True)
        self.target_fps = config.get('target_fps', 30)
        self.frame_skipper = FrameSkipper(
            target_fps=self.target_fps,
            min_skip=config.get('min_skip', 0),
            max_skip=config.get('max_skip', 3)
        ) if self.use_frame_skipping else None

        # GPU optimization
        self.use_gpu = config.get('use_gpu', True)
        if self.use_gpu:
            gpu_available = GPUOptimizer.setup_gpu(
                memory_limit=config.get('gpu_memory_limit', None),
                allow_growth=config.get('gpu_allow_growth', True)
            )

            if gpu_available and config.get('use_mixed_precision', False):
                GPUOptimizer.enable_mixed_precision()

        # Memory optimization
        self.memory_optimizer = MemoryOptimizer(
            cache_size=config.get('cache_size', 128)
        )
        MemoryOptimizer.optimize_cv2_settings()

        # Batch processing
        self.use_batch_processing = config.get('use_batch_processing', False)
        self.batch_processor = BatchProcessor(
            batch_size=config.get('batch_size', 8),
            timeout=config.get('batch_timeout', 0.05)
        ) if self.use_batch_processing else None

        # Multi-threading
        self.use_threaded_stream = config.get('use_threaded_stream', True)
        self.use_thread_pool = config.get('use_thread_pool', False)
        self.num_threads = config.get('num_threads', 4)

        # FPS counter
        self.fps_counter = FPSCounter(window_size=config.get('fps_window', 30))

        print("Performance Optimizer initialized with configuration:")
        print(f"  - Frame skipping: {self.use_frame_skipping}")
        print(f"  - GPU optimization: {self.use_gpu}")
        print(f"  - Batch processing: {self.use_batch_processing}")
        print(f"  - Threaded stream: {self.use_threaded_stream}")
        print(f"  - Thread pool: {self.use_thread_pool}")

    def create_video_stream(self, src=0):
        """
        Create optimized video stream.

        Args:
            src: Video source

        Returns:
            Video stream object
        """
        if self.use_threaded_stream:
            return VideoStreamThreaded(src).start()
        else:
            return cv2.VideoCapture(src)

    def should_process_frame(self, current_fps=None):
        """
        Check if current frame should be processed.

        Args:
            current_fps: Current FPS for adaptive skipping

        Returns:
            Boolean indicating if frame should be processed
        """
        if not self.use_frame_skipping:
            return True

        return self.frame_skipper.should_process(current_fps)

    def update_fps(self):
        """
        Update FPS counter and return current FPS.

        Returns:
            Current FPS
        """
        return self.fps_counter.tick()

    def periodic_cleanup(self):
        """Perform periodic memory cleanup."""
        self.memory_optimizer.periodic_gc()
