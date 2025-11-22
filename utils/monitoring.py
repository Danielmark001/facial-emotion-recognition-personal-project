#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Comprehensive monitoring system for facial emotion recognition.
Tracks performance metrics, agent health, resource usage, and prediction confidence.
"""

import time
import psutil
import threading
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import json
import numpy as np


@dataclass
class PerformanceMetrics:
    """Data class for performance metrics."""
    timestamp: float
    fps: float
    latency_ms: float
    frame_processing_time_ms: float
    face_detection_time_ms: float
    emotion_recognition_time_ms: float
    num_faces_detected: int


@dataclass
class ResourceMetrics:
    """Data class for resource usage metrics."""
    timestamp: float
    cpu_percent: float
    memory_mb: float
    memory_percent: float
    gpu_memory_mb: Optional[float] = None
    gpu_utilization_percent: Optional[float] = None


@dataclass
class PredictionMetrics:
    """Data class for prediction quality metrics."""
    timestamp: float
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    face_id: Optional[int] = None


@dataclass
class ErrorMetrics:
    """Data class for error tracking."""
    timestamp: float
    error_type: str
    error_message: str
    severity: str  # 'low', 'medium', 'high', 'critical'


class MetricsCollector:
    """
    Collects and stores various metrics for monitoring.
    """

    def __init__(self, history_size=1000):
        """
        Initialize metrics collector.

        Args:
            history_size: Maximum number of historical metrics to store
        """
        self.history_size = history_size

        # Performance metrics
        self.performance_metrics = deque(maxlen=history_size)

        # Resource metrics
        self.resource_metrics = deque(maxlen=history_size)

        # Prediction metrics
        self.prediction_metrics = deque(maxlen=history_size)

        # Error metrics
        self.error_metrics = deque(maxlen=history_size)

        # Aggregated statistics
        self.stats = {
            'total_frames': 0,
            'total_faces': 0,
            'total_predictions': 0,
            'total_errors': 0,
            'emotion_counts': defaultdict(int),
            'avg_confidence': 0.0,
            'avg_fps': 0.0,
            'avg_latency_ms': 0.0
        }

        # Thread safety
        self.lock = threading.Lock()

        # Start time
        self.start_time = time.time()

    def add_performance_metric(self, metric: PerformanceMetrics):
        """Add a performance metric."""
        with self.lock:
            self.performance_metrics.append(metric)
            self.stats['total_frames'] += 1
            self.stats['total_faces'] += metric.num_faces_detected

    def add_resource_metric(self, metric: ResourceMetrics):
        """Add a resource usage metric."""
        with self.lock:
            self.resource_metrics.append(metric)

    def add_prediction_metric(self, metric: PredictionMetrics):
        """Add a prediction metric."""
        with self.lock:
            self.prediction_metrics.append(metric)
            self.stats['total_predictions'] += 1
            self.stats['emotion_counts'][metric.emotion] += 1

    def add_error_metric(self, metric: ErrorMetrics):
        """Add an error metric."""
        with self.lock:
            self.error_metrics.append(metric)
            self.stats['total_errors'] += 1

    def get_recent_metrics(self, metric_type='performance', count=100):
        """
        Get recent metrics of a specific type.

        Args:
            metric_type: Type of metrics ('performance', 'resource', 'prediction', 'error')
            count: Number of recent metrics to retrieve

        Returns:
            List of recent metrics
        """
        with self.lock:
            if metric_type == 'performance':
                return list(self.performance_metrics)[-count:]
            elif metric_type == 'resource':
                return list(self.resource_metrics)[-count:]
            elif metric_type == 'prediction':
                return list(self.prediction_metrics)[-count:]
            elif metric_type == 'error':
                return list(self.error_metrics)[-count:]
            else:
                return []

    def get_statistics(self):
        """Get aggregated statistics."""
        with self.lock:
            # Calculate averages from recent metrics
            if self.performance_metrics:
                recent_fps = [m.fps for m in list(self.performance_metrics)[-30:]]
                recent_latency = [m.latency_ms for m in list(self.performance_metrics)[-30:]]
                self.stats['avg_fps'] = sum(recent_fps) / len(recent_fps)
                self.stats['avg_latency_ms'] = sum(recent_latency) / len(recent_latency)

            if self.prediction_metrics:
                recent_confidence = [m.confidence for m in list(self.prediction_metrics)[-100:]]
                self.stats['avg_confidence'] = sum(recent_confidence) / len(recent_confidence)

            # Add uptime
            self.stats['uptime_seconds'] = time.time() - self.start_time

            return self.stats.copy()

    def clear(self):
        """Clear all metrics."""
        with self.lock:
            self.performance_metrics.clear()
            self.resource_metrics.clear()
            self.prediction_metrics.clear()
            self.error_metrics.clear()
            self.stats = {
                'total_frames': 0,
                'total_faces': 0,
                'total_predictions': 0,
                'total_errors': 0,
                'emotion_counts': defaultdict(int),
                'avg_confidence': 0.0,
                'avg_fps': 0.0,
                'avg_latency_ms': 0.0
            }
            self.start_time = time.time()


class ResourceMonitor:
    """
    Monitors system resource usage (CPU, memory, GPU).
    """

    def __init__(self, update_interval=1.0):
        """
        Initialize resource monitor.

        Args:
            update_interval: How often to update resource metrics (seconds)
        """
        self.update_interval = update_interval
        self.process = psutil.Process()
        self.gpu_available = False
        self.latest_metrics = None

        # Try to import GPU monitoring libraries
        try:
            import GPUtil
            self.gpus = GPUtil.getGPUs()
            self.gpu_available = len(self.gpus) > 0
        except ImportError:
            self.gpus = []

    def get_current_metrics(self) -> ResourceMetrics:
        """
        Get current resource usage metrics.

        Returns:
            ResourceMetrics object
        """
        # CPU and memory usage
        cpu_percent = self.process.cpu_percent()
        memory_info = self.process.memory_info()
        memory_mb = memory_info.rss / (1024 * 1024)  # Convert to MB
        memory_percent = self.process.memory_percent()

        # GPU metrics (if available)
        gpu_memory_mb = None
        gpu_utilization_percent = None

        if self.gpu_available and self.gpus:
            try:
                import GPUtil
                self.gpus = GPUtil.getGPUs()  # Refresh GPU list
                if self.gpus:
                    gpu = self.gpus[0]  # Use first GPU
                    gpu_memory_mb = gpu.memoryUsed
                    gpu_utilization_percent = gpu.load * 100
            except Exception as e:
                pass

        metrics = ResourceMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_mb=memory_mb,
            memory_percent=memory_percent,
            gpu_memory_mb=gpu_memory_mb,
            gpu_utilization_percent=gpu_utilization_percent
        )

        self.latest_metrics = metrics
        return metrics

    def get_system_info(self) -> Dict[str, Any]:
        """
        Get system information.

        Returns:
            Dictionary with system details
        """
        info = {
            'cpu_count': psutil.cpu_count(),
            'total_memory_mb': psutil.virtual_memory().total / (1024 * 1024),
            'platform': psutil.os.name
        }

        if self.gpu_available and self.gpus:
            info['gpu_name'] = self.gpus[0].name
            info['gpu_memory_total_mb'] = self.gpus[0].memoryTotal

        return info


class AgentHealthMonitor:
    """
    Monitors health of the multi-agent system.
    Tracks agent status, communication, and failures.
    """

    def __init__(self):
        """Initialize agent health monitor."""
        self.agents = {}
        self.agent_metrics = defaultdict(lambda: {
            'status': 'unknown',
            'last_heartbeat': 0,
            'total_tasks': 0,
            'successful_tasks': 0,
            'failed_tasks': 0,
            'avg_response_time': 0.0,
            'response_times': deque(maxlen=100)
        })
        self.lock = threading.Lock()

    def register_agent(self, agent_id: str, agent_type: str):
        """
        Register a new agent.

        Args:
            agent_id: Unique identifier for the agent
            agent_type: Type of agent (e.g., 'detector', 'classifier', 'coordinator')
        """
        with self.lock:
            self.agents[agent_id] = {
                'type': agent_type,
                'registered_at': time.time(),
                'status': 'active'
            }
            self.agent_metrics[agent_id]['status'] = 'active'

    def heartbeat(self, agent_id: str):
        """
        Record agent heartbeat.

        Args:
            agent_id: Agent identifier
        """
        with self.lock:
            if agent_id in self.agents:
                self.agent_metrics[agent_id]['last_heartbeat'] = time.time()
                self.agent_metrics[agent_id]['status'] = 'active'

    def record_task(self, agent_id: str, success: bool, response_time: float):
        """
        Record task execution metrics.

        Args:
            agent_id: Agent identifier
            success: Whether task was successful
            response_time: Task response time in seconds
        """
        with self.lock:
            if agent_id in self.agents:
                metrics = self.agent_metrics[agent_id]
                metrics['total_tasks'] += 1

                if success:
                    metrics['successful_tasks'] += 1
                else:
                    metrics['failed_tasks'] += 1

                metrics['response_times'].append(response_time)
                if metrics['response_times']:
                    metrics['avg_response_time'] = sum(metrics['response_times']) / len(metrics['response_times'])

    def check_agent_health(self, agent_id: str, timeout: float = 5.0) -> str:
        """
        Check health status of an agent.

        Args:
            agent_id: Agent identifier
            timeout: Timeout in seconds for considering agent unhealthy

        Returns:
            Health status ('healthy', 'degraded', 'unhealthy', 'unknown')
        """
        with self.lock:
            if agent_id not in self.agents:
                return 'unknown'

            metrics = self.agent_metrics[agent_id]
            last_heartbeat = metrics['last_heartbeat']

            # Check if agent has timed out
            if last_heartbeat == 0 or (time.time() - last_heartbeat) > timeout:
                metrics['status'] = 'unhealthy'
                return 'unhealthy'

            # Check task success rate
            total_tasks = metrics['total_tasks']
            if total_tasks > 10:  # Only check if we have enough data
                success_rate = metrics['successful_tasks'] / total_tasks
                if success_rate < 0.5:
                    metrics['status'] = 'unhealthy'
                    return 'unhealthy'
                elif success_rate < 0.8:
                    metrics['status'] = 'degraded'
                    return 'degraded'

            metrics['status'] = 'healthy'
            return 'healthy'

    def get_all_agents_health(self) -> Dict[str, Dict]:
        """
        Get health status of all agents.

        Returns:
            Dictionary mapping agent_id to health metrics
        """
        with self.lock:
            health_report = {}
            for agent_id in self.agents:
                health_status = self.check_agent_health(agent_id)
                health_report[agent_id] = {
                    'type': self.agents[agent_id]['type'],
                    'status': health_status,
                    'metrics': dict(self.agent_metrics[agent_id])
                }
            return health_report

    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of agent system health.

        Returns:
            Summary dictionary
        """
        health_report = self.get_all_agents_health()

        summary = {
            'total_agents': len(self.agents),
            'healthy_agents': sum(1 for a in health_report.values() if a['status'] == 'healthy'),
            'degraded_agents': sum(1 for a in health_report.values() if a['status'] == 'degraded'),
            'unhealthy_agents': sum(1 for a in health_report.values() if a['status'] == 'unhealthy'),
            'unknown_agents': sum(1 for a in health_report.values() if a['status'] == 'unknown')
        }

        return summary


class ConfidenceTracker:
    """
    Tracks prediction confidence over time to detect model degradation.
    """

    def __init__(self, window_size=1000):
        """
        Initialize confidence tracker.

        Args:
            window_size: Number of predictions to track
        """
        self.window_size = window_size
        self.confidences = deque(maxlen=window_size)
        self.emotion_confidences = defaultdict(lambda: deque(maxlen=window_size))
        self.lock = threading.Lock()

    def record_prediction(self, emotion: str, confidence: float):
        """
        Record a prediction.

        Args:
            emotion: Predicted emotion
            confidence: Prediction confidence (0-1)
        """
        with self.lock:
            self.confidences.append(confidence)
            self.emotion_confidences[emotion].append(confidence)

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get confidence statistics.

        Returns:
            Dictionary with statistics
        """
        with self.lock:
            if not self.confidences:
                return {
                    'avg_confidence': 0.0,
                    'min_confidence': 0.0,
                    'max_confidence': 0.0,
                    'std_confidence': 0.0,
                    'low_confidence_rate': 0.0
                }

            confidences_array = np.array(list(self.confidences))

            # Calculate overall statistics
            stats = {
                'avg_confidence': float(np.mean(confidences_array)),
                'min_confidence': float(np.min(confidences_array)),
                'max_confidence': float(np.max(confidences_array)),
                'std_confidence': float(np.std(confidences_array)),
                'low_confidence_rate': float(np.sum(confidences_array < 0.5) / len(confidences_array))
            }

            # Per-emotion statistics
            stats['per_emotion'] = {}
            for emotion, conf_list in self.emotion_confidences.items():
                if conf_list:
                    conf_array = np.array(list(conf_list))
                    stats['per_emotion'][emotion] = {
                        'avg_confidence': float(np.mean(conf_array)),
                        'count': len(conf_list)
                    }

            return stats

    def detect_degradation(self, threshold: float = 0.1) -> bool:
        """
        Detect if model confidence has degraded.

        Args:
            threshold: Threshold for degradation detection

        Returns:
            True if degradation detected
        """
        with self.lock:
            if len(self.confidences) < 100:  # Need enough data
                return False

            # Compare recent confidence to historical
            recent = list(self.confidences)[-50:]
            historical = list(self.confidences)[:-50]

            recent_avg = np.mean(recent)
            historical_avg = np.mean(historical)

            # Check if recent confidence has dropped significantly
            return (historical_avg - recent_avg) > threshold


class MonitoringSystem:
    """
    Main monitoring system that combines all monitoring components.
    """

    def __init__(self, config=None):
        """
        Initialize monitoring system.

        Args:
            config: Configuration dictionary
        """
        if config is None:
            config = {}

        # Components
        self.metrics_collector = MetricsCollector(
            history_size=config.get('history_size', 1000)
        )
        self.resource_monitor = ResourceMonitor(
            update_interval=config.get('resource_update_interval', 1.0)
        )
        self.agent_health_monitor = AgentHealthMonitor()
        self.confidence_tracker = ConfidenceTracker(
            window_size=config.get('confidence_window', 1000)
        )

        # Background monitoring thread
        self.monitoring_active = False
        self.monitoring_thread = None
        self.monitoring_interval = config.get('monitoring_interval', 1.0)

        print("Monitoring System initialized")

    def start_monitoring(self):
        """Start background monitoring thread."""
        if not self.monitoring_active:
            self.monitoring_active = True
            self.monitoring_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitoring_thread.start()
            print("Background monitoring started")

    def stop_monitoring(self):
        """Stop background monitoring thread."""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=2.0)
        print("Background monitoring stopped")

    def _monitor_loop(self):
        """Background monitoring loop."""
        while self.monitoring_active:
            try:
                # Collect resource metrics
                resource_metrics = self.resource_monitor.get_current_metrics()
                self.metrics_collector.add_resource_metric(resource_metrics)

                # Sleep until next update
                time.sleep(self.monitoring_interval)
            except Exception as e:
                print(f"Error in monitoring loop: {e}")

    def record_frame_processing(self, fps: float, latency_ms: float,
                                frame_time_ms: float, detection_time_ms: float,
                                recognition_time_ms: float, num_faces: int):
        """Record frame processing metrics."""
        metric = PerformanceMetrics(
            timestamp=time.time(),
            fps=fps,
            latency_ms=latency_ms,
            frame_processing_time_ms=frame_time_ms,
            face_detection_time_ms=detection_time_ms,
            emotion_recognition_time_ms=recognition_time_ms,
            num_faces_detected=num_faces
        )
        self.metrics_collector.add_performance_metric(metric)

    def record_prediction(self, emotion: str, confidence: float,
                         probabilities: Dict[str, float], face_id: Optional[int] = None):
        """Record prediction metrics."""
        metric = PredictionMetrics(
            timestamp=time.time(),
            emotion=emotion,
            confidence=confidence,
            probabilities=probabilities,
            face_id=face_id
        )
        self.metrics_collector.add_prediction_metric(metric)
        self.confidence_tracker.record_prediction(emotion, confidence)

    def record_error(self, error_type: str, error_message: str, severity: str = 'medium'):
        """Record error metrics."""
        metric = ErrorMetrics(
            timestamp=time.time(),
            error_type=error_type,
            error_message=error_message,
            severity=severity
        )
        self.metrics_collector.add_error_metric(metric)

    def get_dashboard_data(self) -> Dict[str, Any]:
        """
        Get all monitoring data for dashboard display.

        Returns:
            Dictionary with all monitoring data
        """
        return {
            'statistics': self.metrics_collector.get_statistics(),
            'recent_performance': [
                {
                    'timestamp': m.timestamp,
                    'fps': m.fps,
                    'latency_ms': m.latency_ms,
                    'num_faces': m.num_faces_detected
                }
                for m in self.metrics_collector.get_recent_metrics('performance', 100)
            ],
            'resource_usage': {
                'current': self.resource_monitor.latest_metrics.__dict__ if self.resource_monitor.latest_metrics else {},
                'system_info': self.resource_monitor.get_system_info()
            },
            'agent_health': self.agent_health_monitor.get_all_agents_health(),
            'agent_summary': self.agent_health_monitor.get_summary(),
            'confidence_stats': self.confidence_tracker.get_statistics(),
            'confidence_degradation': self.confidence_tracker.detect_degradation()
        }

    def export_metrics(self, filepath: str):
        """
        Export metrics to JSON file.

        Args:
            filepath: Path to output file
        """
        data = self.get_dashboard_data()

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)

        print(f"Metrics exported to {filepath}")

    def print_summary(self):
        """Print monitoring summary to console."""
        stats = self.metrics_collector.get_statistics()
        confidence_stats = self.confidence_tracker.get_statistics()
        resource_metrics = self.resource_monitor.latest_metrics

        print("\n" + "="*60)
        print("MONITORING SUMMARY")
        print("="*60)

        print(f"\nPerformance:")
        print(f"  Total Frames: {stats['total_frames']}")
        print(f"  Total Faces Detected: {stats['total_faces']}")
        print(f"  Total Predictions: {stats['total_predictions']}")
        print(f"  Average FPS: {stats['avg_fps']:.2f}")
        print(f"  Average Latency: {stats['avg_latency_ms']:.2f} ms")
        print(f"  Uptime: {stats['uptime_seconds']:.2f} seconds")

        print(f"\nPrediction Confidence:")
        print(f"  Average Confidence: {confidence_stats['avg_confidence']:.3f}")
        print(f"  Low Confidence Rate: {confidence_stats['low_confidence_rate']:.1%}")

        print(f"\nEmotion Distribution:")
        for emotion, count in sorted(stats['emotion_counts'].items(), key=lambda x: x[1], reverse=True):
            percentage = (count / stats['total_predictions'] * 100) if stats['total_predictions'] > 0 else 0
            print(f"  {emotion}: {count} ({percentage:.1f}%)")

        if resource_metrics:
            print(f"\nResource Usage:")
            print(f"  CPU: {resource_metrics.cpu_percent:.1f}%")
            print(f"  Memory: {resource_metrics.memory_mb:.1f} MB ({resource_metrics.memory_percent:.1f}%)")
            if resource_metrics.gpu_memory_mb:
                print(f"  GPU Memory: {resource_metrics.gpu_memory_mb:.1f} MB")
                print(f"  GPU Utilization: {resource_metrics.gpu_utilization_percent:.1f}%")

        print(f"\nErrors: {stats['total_errors']}")

        print("="*60 + "\n")
