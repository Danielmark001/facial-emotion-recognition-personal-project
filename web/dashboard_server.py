#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Flask backend server for the monitoring dashboard.
Provides REST API endpoints for monitoring data.
"""

import os
import sys
from flask import Flask, jsonify, send_from_directory, request
from flask_cors import CORS
import threading
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.monitoring import MonitoringSystem

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Global monitoring system instance
monitoring_system = None
monitoring_lock = threading.Lock()


def get_monitoring_system():
    """
    Get or create the global monitoring system instance.

    Returns:
        MonitoringSystem instance
    """
    global monitoring_system
    with monitoring_lock:
        if monitoring_system is None:
            monitoring_system = MonitoringSystem()
            monitoring_system.start_monitoring()
        return monitoring_system


@app.route('/')
def index():
    """Serve the main dashboard page."""
    return send_from_directory('.', 'monitoring_dashboard.html')


@app.route('/api/dashboard')
def get_dashboard_data():
    """
    Get all dashboard data.

    Returns:
        JSON response with monitoring data
    """
    try:
        monitor = get_monitoring_system()
        data = monitor.get_dashboard_data()
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/statistics')
def get_statistics():
    """
    Get system statistics.

    Returns:
        JSON response with statistics
    """
    try:
        monitor = get_monitoring_system()
        stats = monitor.metrics_collector.get_statistics()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/performance')
def get_performance_metrics():
    """
    Get recent performance metrics.

    Query parameters:
        count: Number of recent metrics to retrieve (default: 100)

    Returns:
        JSON response with performance metrics
    """
    try:
        count = request.args.get('count', default=100, type=int)
        monitor = get_monitoring_system()
        metrics = monitor.metrics_collector.get_recent_metrics('performance', count)

        # Convert to JSON-serializable format
        metrics_data = [
            {
                'timestamp': m.timestamp,
                'fps': m.fps,
                'latency_ms': m.latency_ms,
                'frame_processing_time_ms': m.frame_processing_time_ms,
                'face_detection_time_ms': m.face_detection_time_ms,
                'emotion_recognition_time_ms': m.emotion_recognition_time_ms,
                'num_faces_detected': m.num_faces_detected
            }
            for m in metrics
        ]

        return jsonify(metrics_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/resource')
def get_resource_metrics():
    """
    Get current resource usage metrics.

    Returns:
        JSON response with resource metrics
    """
    try:
        monitor = get_monitoring_system()
        resource_metrics = monitor.resource_monitor.get_current_metrics()

        data = {
            'timestamp': resource_metrics.timestamp,
            'cpu_percent': resource_metrics.cpu_percent,
            'memory_mb': resource_metrics.memory_mb,
            'memory_percent': resource_metrics.memory_percent,
            'gpu_memory_mb': resource_metrics.gpu_memory_mb,
            'gpu_utilization_percent': resource_metrics.gpu_utilization_percent
        }

        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/agent-health')
def get_agent_health():
    """
    Get agent health status.

    Returns:
        JSON response with agent health data
    """
    try:
        monitor = get_monitoring_system()
        health = monitor.agent_health_monitor.get_all_agents_health()
        summary = monitor.agent_health_monitor.get_summary()

        return jsonify({
            'agents': health,
            'summary': summary
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/confidence')
def get_confidence_stats():
    """
    Get confidence statistics.

    Returns:
        JSON response with confidence stats
    """
    try:
        monitor = get_monitoring_system()
        stats = monitor.confidence_tracker.get_statistics()
        degradation = monitor.confidence_tracker.detect_degradation()

        return jsonify({
            'statistics': stats,
            'degradation_detected': degradation
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predictions')
def get_predictions():
    """
    Get recent prediction metrics.

    Query parameters:
        count: Number of recent predictions to retrieve (default: 100)

    Returns:
        JSON response with prediction metrics
    """
    try:
        count = request.args.get('count', default=100, type=int)
        monitor = get_monitoring_system()
        metrics = monitor.metrics_collector.get_recent_metrics('prediction', count)

        # Convert to JSON-serializable format
        predictions_data = [
            {
                'timestamp': m.timestamp,
                'emotion': m.emotion,
                'confidence': m.confidence,
                'probabilities': m.probabilities,
                'face_id': m.face_id
            }
            for m in metrics
        ]

        return jsonify(predictions_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/errors')
def get_errors():
    """
    Get recent error metrics.

    Query parameters:
        count: Number of recent errors to retrieve (default: 50)

    Returns:
        JSON response with error metrics
    """
    try:
        count = request.args.get('count', default=50, type=int)
        monitor = get_monitoring_system()
        metrics = monitor.metrics_collector.get_recent_metrics('error', count)

        # Convert to JSON-serializable format
        errors_data = [
            {
                'timestamp': m.timestamp,
                'error_type': m.error_type,
                'error_message': m.error_message,
                'severity': m.severity
            }
            for m in metrics
        ]

        return jsonify(errors_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/record/performance', methods=['POST'])
def record_performance():
    """
    Record frame processing performance metrics.

    Request body (JSON):
        {
            "fps": float,
            "latency_ms": float,
            "frame_time_ms": float,
            "detection_time_ms": float,
            "recognition_time_ms": float,
            "num_faces": int
        }

    Returns:
        JSON response with success status
    """
    try:
        data = request.json
        monitor = get_monitoring_system()

        monitor.record_frame_processing(
            fps=data.get('fps', 0),
            latency_ms=data.get('latency_ms', 0),
            frame_time_ms=data.get('frame_time_ms', 0),
            detection_time_ms=data.get('detection_time_ms', 0),
            recognition_time_ms=data.get('recognition_time_ms', 0),
            num_faces=data.get('num_faces', 0)
        )

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/record/prediction', methods=['POST'])
def record_prediction():
    """
    Record prediction metrics.

    Request body (JSON):
        {
            "emotion": str,
            "confidence": float,
            "probabilities": dict,
            "face_id": int (optional)
        }

    Returns:
        JSON response with success status
    """
    try:
        data = request.json
        monitor = get_monitoring_system()

        monitor.record_prediction(
            emotion=data.get('emotion', 'unknown'),
            confidence=data.get('confidence', 0),
            probabilities=data.get('probabilities', {}),
            face_id=data.get('face_id')
        )

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/record/error', methods=['POST'])
def record_error():
    """
    Record error metrics.

    Request body (JSON):
        {
            "error_type": str,
            "error_message": str,
            "severity": str (optional, default: "medium")
        }

    Returns:
        JSON response with success status
    """
    try:
        data = request.json
        monitor = get_monitoring_system()

        monitor.record_error(
            error_type=data.get('error_type', 'unknown'),
            error_message=data.get('error_message', ''),
            severity=data.get('severity', 'medium')
        )

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/export', methods=['POST'])
def export_metrics():
    """
    Export metrics to JSON file.

    Request body (JSON):
        {
            "filepath": str (optional)
        }

    Returns:
        JSON response with export status
    """
    try:
        data = request.json or {}
        filepath = data.get('filepath', 'monitoring_export.json')

        monitor = get_monitoring_system()
        monitor.export_metrics(filepath)

        return jsonify({
            'success': True,
            'filepath': filepath
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/reset', methods=['POST'])
def reset_metrics():
    """
    Reset all monitoring metrics.

    Returns:
        JSON response with reset status
    """
    try:
        monitor = get_monitoring_system()
        monitor.metrics_collector.clear()

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health')
def health_check():
    """
    Health check endpoint.

    Returns:
        JSON response with server health status
    """
    return jsonify({
        'status': 'healthy',
        'timestamp': time.time(),
        'monitoring_active': monitoring_system is not None
    })


def run_server(host='0.0.0.0', port=5000, debug=False):
    """
    Run the Flask server.

    Args:
        host: Host address to bind to
        port: Port number to listen on
        debug: Whether to run in debug mode
    """
    print(f"\n{'='*60}")
    print("Monitoring Dashboard Server")
    print(f"{'='*60}")
    print(f"Server starting at http://{host}:{port}")
    print(f"Dashboard URL: http://localhost:{port}")
    print(f"API Base URL: http://localhost:{port}/api")
    print(f"\nAvailable endpoints:")
    print(f"  GET  /api/dashboard         - Get all dashboard data")
    print(f"  GET  /api/statistics        - Get statistics")
    print(f"  GET  /api/performance       - Get performance metrics")
    print(f"  GET  /api/resource          - Get resource usage")
    print(f"  GET  /api/agent-health      - Get agent health status")
    print(f"  GET  /api/confidence        - Get confidence statistics")
    print(f"  GET  /api/predictions       - Get predictions")
    print(f"  GET  /api/errors            - Get errors")
    print(f"  POST /api/record/performance - Record performance metric")
    print(f"  POST /api/record/prediction - Record prediction")
    print(f"  POST /api/record/error      - Record error")
    print(f"  POST /api/export            - Export metrics to file")
    print(f"  POST /api/reset             - Reset all metrics")
    print(f"  GET  /api/health            - Health check")
    print(f"{'='*60}\n")

    # Initialize monitoring system
    get_monitoring_system()

    # Run Flask app
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Monitoring Dashboard Server')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host address to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port number to listen on (default: 5000)')
    parser.add_argument('--debug', action='store_true',
                       help='Run in debug mode')

    args = parser.parse_args()

    run_server(host=args.host, port=args.port, debug=args.debug)
