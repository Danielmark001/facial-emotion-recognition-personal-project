#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Profiling tools for facial emotion recognition system.
Provides detailed performance profiling and analysis.
"""

import time
import functools
import cProfile
import pstats
import io
from typing import Callable, Any, Dict, List, Optional
from contextlib import contextmanager
from collections import defaultdict
import json
import sys


class Timer:
    """
    Context manager for timing code blocks.
    """

    def __init__(self, name: str = "Timer", verbose: bool = True):
        """
        Initialize timer.

        Args:
            name: Name for the timer
            verbose: Whether to print results
        """
        self.name = name
        self.verbose = verbose
        self.start_time = None
        self.end_time = None
        self.elapsed = None

    def __enter__(self):
        """Start timing."""
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop timing and optionally print results."""
        self.end_time = time.perf_counter()
        self.elapsed = self.end_time - self.start_time

        if self.verbose:
            print(f"{self.name}: {self.elapsed*1000:.3f} ms")

    def get_elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        return self.elapsed * 1000 if self.elapsed else 0.0

    def get_elapsed_seconds(self) -> float:
        """Get elapsed time in seconds."""
        return self.elapsed if self.elapsed else 0.0


class FunctionProfiler:
    """
    Decorator for profiling function execution time.
    """

    def __init__(self, name: Optional[str] = None):
        """
        Initialize function profiler.

        Args:
            name: Optional custom name for the profiler
        """
        self.name = name
        self.call_times = []
        self.total_calls = 0
        self.total_time = 0.0

    def __call__(self, func: Callable) -> Callable:
        """
        Decorator that profiles function execution.

        Args:
            func: Function to profile

        Returns:
            Wrapped function
        """
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            end_time = time.perf_counter()

            elapsed = end_time - start_time
            self.call_times.append(elapsed)
            self.total_calls += 1
            self.total_time += elapsed

            return result

        wrapper.profiler = self
        return wrapper

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get profiling statistics.

        Returns:
            Dictionary with statistics
        """
        if not self.call_times:
            return {
                'total_calls': 0,
                'total_time_ms': 0.0,
                'avg_time_ms': 0.0,
                'min_time_ms': 0.0,
                'max_time_ms': 0.0
            }

        return {
            'total_calls': self.total_calls,
            'total_time_ms': self.total_time * 1000,
            'avg_time_ms': (self.total_time / self.total_calls) * 1000,
            'min_time_ms': min(self.call_times) * 1000,
            'max_time_ms': max(self.call_times) * 1000
        }

    def print_statistics(self):
        """Print profiling statistics."""
        stats = self.get_statistics()
        name = self.name or "Function"

        print(f"\n{name} Profiling Statistics:")
        print(f"  Total Calls: {stats['total_calls']}")
        print(f"  Total Time: {stats['total_time_ms']:.3f} ms")
        print(f"  Average Time: {stats['avg_time_ms']:.3f} ms")
        print(f"  Min Time: {stats['min_time_ms']:.3f} ms")
        print(f"  Max Time: {stats['max_time_ms']:.3f} ms")

    def reset(self):
        """Reset profiling statistics."""
        self.call_times = []
        self.total_calls = 0
        self.total_time = 0.0


class PerformanceProfiler:
    """
    Comprehensive performance profiler for the entire system.
    """

    def __init__(self):
        """Initialize performance profiler."""
        self.timers = defaultdict(list)
        self.counters = defaultdict(int)
        self.active_timers = {}

    def start_timer(self, name: str):
        """
        Start a named timer.

        Args:
            name: Timer name
        """
        self.active_timers[name] = time.perf_counter()

    def stop_timer(self, name: str) -> float:
        """
        Stop a named timer and record the duration.

        Args:
            name: Timer name

        Returns:
            Elapsed time in milliseconds
        """
        if name not in self.active_timers:
            print(f"Warning: Timer '{name}' was not started")
            return 0.0

        start_time = self.active_timers.pop(name)
        elapsed = time.perf_counter() - start_time
        self.timers[name].append(elapsed)

        return elapsed * 1000  # Return in milliseconds

    @contextmanager
    def profile(self, name: str):
        """
        Context manager for profiling a code block.

        Args:
            name: Name for the profiled section

        Example:
            with profiler.profile('face_detection'):
                detect_faces(frame)
        """
        self.start_timer(name)
        try:
            yield
        finally:
            self.stop_timer(name)

    def increment_counter(self, name: str, value: int = 1):
        """
        Increment a named counter.

        Args:
            name: Counter name
            value: Amount to increment
        """
        self.counters[name] += value

    def get_timer_stats(self, name: str) -> Dict[str, float]:
        """
        Get statistics for a specific timer.

        Args:
            name: Timer name

        Returns:
            Dictionary with statistics
        """
        if name not in self.timers or not self.timers[name]:
            return {
                'count': 0,
                'total_ms': 0.0,
                'avg_ms': 0.0,
                'min_ms': 0.0,
                'max_ms': 0.0
            }

        times = self.timers[name]
        total = sum(times)

        return {
            'count': len(times),
            'total_ms': total * 1000,
            'avg_ms': (total / len(times)) * 1000,
            'min_ms': min(times) * 1000,
            'max_ms': max(times) * 1000
        }

    def get_all_stats(self) -> Dict[str, Any]:
        """
        Get all profiling statistics.

        Returns:
            Dictionary with all timer and counter stats
        """
        stats = {
            'timers': {},
            'counters': dict(self.counters)
        }

        for timer_name in self.timers:
            stats['timers'][timer_name] = self.get_timer_stats(timer_name)

        return stats

    def print_report(self):
        """Print comprehensive profiling report."""
        stats = self.get_all_stats()

        print("\n" + "="*60)
        print("PERFORMANCE PROFILING REPORT")
        print("="*60)

        # Print timer statistics
        if stats['timers']:
            print("\nTimer Statistics:")
            print("-" * 60)

            # Sort by total time (descending)
            sorted_timers = sorted(
                stats['timers'].items(),
                key=lambda x: x[1]['total_ms'],
                reverse=True
            )

            for timer_name, timer_stats in sorted_timers:
                print(f"\n{timer_name}:")
                print(f"  Calls: {timer_stats['count']}")
                print(f"  Total: {timer_stats['total_ms']:.3f} ms")
                print(f"  Average: {timer_stats['avg_ms']:.3f} ms")
                print(f"  Min: {timer_stats['min_ms']:.3f} ms")
                print(f"  Max: {timer_stats['max_ms']:.3f} ms")

        # Print counter statistics
        if stats['counters']:
            print("\nCounter Statistics:")
            print("-" * 60)

            sorted_counters = sorted(
                stats['counters'].items(),
                key=lambda x: x[1],
                reverse=True
            )

            for counter_name, count in sorted_counters:
                print(f"  {counter_name}: {count}")

        print("\n" + "="*60 + "\n")

    def export_report(self, filepath: str):
        """
        Export profiling report to JSON file.

        Args:
            filepath: Output file path
        """
        stats = self.get_all_stats()

        with open(filepath, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"Profiling report exported to {filepath}")

    def reset(self):
        """Reset all profiling data."""
        self.timers.clear()
        self.counters.clear()
        self.active_timers.clear()


class CPUProfiler:
    """
    CPU profiling using cProfile.
    """

    def __init__(self):
        """Initialize CPU profiler."""
        self.profiler = cProfile.Profile()
        self.is_running = False

    def start(self):
        """Start CPU profiling."""
        self.profiler.enable()
        self.is_running = True
        print("CPU profiling started")

    def stop(self):
        """Stop CPU profiling."""
        if self.is_running:
            self.profiler.disable()
            self.is_running = False
            print("CPU profiling stopped")

    @contextmanager
    def profile(self):
        """
        Context manager for CPU profiling.

        Example:
            with cpu_profiler.profile():
                # Code to profile
                process_frames()
        """
        self.start()
        try:
            yield
        finally:
            self.stop()

    def print_stats(self, sort_by: str = 'cumulative', top_n: int = 20):
        """
        Print profiling statistics.

        Args:
            sort_by: Sorting criterion ('cumulative', 'time', 'calls')
            top_n: Number of top entries to show
        """
        if not self.is_running and self.profiler:
            s = io.StringIO()
            ps = pstats.Stats(self.profiler, stream=s)
            ps.strip_dirs()
            ps.sort_stats(sort_by)
            ps.print_stats(top_n)
            print(s.getvalue())

    def save_stats(self, filepath: str):
        """
        Save profiling statistics to file.

        Args:
            filepath: Output file path
        """
        self.profiler.dump_stats(filepath)
        print(f"CPU profiling stats saved to {filepath}")


class MemoryProfiler:
    """
    Memory profiling for detecting memory leaks and usage patterns.
    """

    def __init__(self):
        """Initialize memory profiler."""
        try:
            import psutil
            self.process = psutil.Process()
            self.available = True
        except ImportError:
            print("Warning: psutil not available. Memory profiling disabled.")
            self.available = False

        self.snapshots = []

    def take_snapshot(self, label: str = ""):
        """
        Take a memory snapshot.

        Args:
            label: Optional label for the snapshot
        """
        if not self.available:
            return

        memory_info = self.process.memory_info()

        snapshot = {
            'label': label,
            'timestamp': time.time(),
            'rss_mb': memory_info.rss / (1024 * 1024),  # Resident Set Size
            'vms_mb': memory_info.vms / (1024 * 1024),  # Virtual Memory Size
            'percent': self.process.memory_percent()
        }

        self.snapshots.append(snapshot)
        return snapshot

    def get_memory_diff(self, start_idx: int = 0, end_idx: int = -1) -> Dict[str, float]:
        """
        Calculate memory difference between snapshots.

        Args:
            start_idx: Index of start snapshot
            end_idx: Index of end snapshot

        Returns:
            Dictionary with memory differences
        """
        if not self.snapshots or len(self.snapshots) < 2:
            return {'rss_mb_diff': 0.0, 'vms_mb_diff': 0.0}

        start = self.snapshots[start_idx]
        end = self.snapshots[end_idx]

        return {
            'rss_mb_diff': end['rss_mb'] - start['rss_mb'],
            'vms_mb_diff': end['vms_mb'] - start['vms_mb'],
            'time_diff_seconds': end['timestamp'] - start['timestamp']
        }

    def print_snapshots(self):
        """Print all memory snapshots."""
        if not self.snapshots:
            print("No memory snapshots available")
            return

        print("\n" + "="*60)
        print("MEMORY SNAPSHOTS")
        print("="*60)

        for i, snapshot in enumerate(self.snapshots):
            print(f"\nSnapshot {i}: {snapshot['label']}")
            print(f"  RSS: {snapshot['rss_mb']:.2f} MB")
            print(f"  VMS: {snapshot['vms_mb']:.2f} MB")
            print(f"  Percent: {snapshot['percent']:.2f}%")

            if i > 0:
                diff = self.get_memory_diff(i-1, i)
                print(f"  Change from previous: {diff['rss_mb_diff']:+.2f} MB")

        print("\n" + "="*60 + "\n")

    def detect_memory_leak(self, threshold_mb: float = 10.0) -> bool:
        """
        Detect potential memory leaks.

        Args:
            threshold_mb: Threshold for memory increase (MB)

        Returns:
            True if potential leak detected
        """
        if len(self.snapshots) < 3:
            return False

        # Check if memory is consistently increasing
        diff = self.get_memory_diff(0, -1)
        total_increase = diff['rss_mb_diff']

        return total_increase > threshold_mb


class SystemProfiler:
    """
    Comprehensive system profiler that combines all profiling tools.
    """

    def __init__(self):
        """Initialize system profiler."""
        self.performance_profiler = PerformanceProfiler()
        self.cpu_profiler = CPUProfiler()
        self.memory_profiler = MemoryProfiler()

        print("System Profiler initialized")

    def profile_function(self, name: Optional[str] = None):
        """
        Decorator for profiling functions.

        Args:
            name: Optional custom name

        Returns:
            Function decorator
        """
        return FunctionProfiler(name)

    @contextmanager
    def profile_section(self, name: str, include_memory: bool = False):
        """
        Profile a code section.

        Args:
            name: Name for the section
            include_memory: Whether to include memory profiling

        Example:
            with system_profiler.profile_section('face_detection'):
                detect_faces(frame)
        """
        if include_memory:
            self.memory_profiler.take_snapshot(f"{name}_start")

        with self.performance_profiler.profile(name):
            yield

        if include_memory:
            self.memory_profiler.take_snapshot(f"{name}_end")

    def start_cpu_profiling(self):
        """Start CPU profiling."""
        self.cpu_profiler.start()

    def stop_cpu_profiling(self):
        """Stop CPU profiling."""
        self.cpu_profiler.stop()

    def print_comprehensive_report(self):
        """Print comprehensive profiling report."""
        print("\n" + "="*60)
        print("COMPREHENSIVE SYSTEM PROFILING REPORT")
        print("="*60)

        # Performance profiling
        self.performance_profiler.print_report()

        # Memory profiling
        self.memory_profiler.print_snapshots()

        # CPU profiling
        if self.cpu_profiler.is_running:
            print("\nNote: CPU profiler is still running. Stop it to see results.")
        else:
            print("\nCPU Profiling (Top 10 functions):")
            print("-" * 60)
            self.cpu_profiler.print_stats(top_n=10)

    def export_reports(self, base_filepath: str):
        """
        Export all profiling reports.

        Args:
            base_filepath: Base path for output files (without extension)
        """
        # Export performance report
        self.performance_profiler.export_report(f"{base_filepath}_performance.json")

        # Export CPU profiling stats
        self.cpu_profiler.save_stats(f"{base_filepath}_cpu.prof")

        print(f"All profiling reports exported with base path: {base_filepath}")

    def reset(self):
        """Reset all profilers."""
        self.performance_profiler.reset()
        self.memory_profiler.snapshots.clear()
        print("All profilers reset")


# Global profiler instance for easy access
_global_profiler = None


def get_profiler() -> SystemProfiler:
    """
    Get global profiler instance.

    Returns:
        Global SystemProfiler instance
    """
    global _global_profiler
    if _global_profiler is None:
        _global_profiler = SystemProfiler()
    return _global_profiler


# Convenience decorators
def profile(name: Optional[str] = None):
    """
    Convenience decorator for profiling functions.

    Args:
        name: Optional custom name

    Example:
        @profile('my_function')
        def my_function():
            pass
    """
    return FunctionProfiler(name)


@contextmanager
def profile_section(name: str, include_memory: bool = False):
    """
    Convenience context manager for profiling sections.

    Args:
        name: Section name
        include_memory: Whether to include memory profiling

    Example:
        with profile_section('processing'):
            process_data()
    """
    profiler = get_profiler()
    with profiler.profile_section(name, include_memory):
        yield
