#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Optimized real-time facial expression recognition demo.
Demonstrates all performance optimizations and monitoring features.
"""

import os
import cv2
import numpy as np
import argparse
import yaml
import time

from utils.face_detector import FaceDetector
from utils.visualization import draw_results
from models.optimized_classifier import OptimizedExpressionClassifier
from utils.performance import PerformanceOptimizer
from utils.monitoring import MonitoringSystem
from utils.profiler import get_profiler


def load_config(config_path='config/performance_config.yaml', preset=None):
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file
        preset: Preset name to use (overrides config)

    Returns:
        Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Apply preset if specified
        if preset and preset in config.get('presets', {}):
            print(f"Applying preset: {preset}")
            preset_config = config['presets'][preset]
            # Merge preset into main config (preset overrides)
            for key in preset_config:
                if key in config:
                    if isinstance(config[key], dict) and isinstance(preset_config[key], dict):
                        config[key].update(preset_config[key])
                    else:
                        config[key] = preset_config[key]

        return config

    except FileNotFoundError:
        print(f"Config file not found: {config_path}")
        print("Using default configuration")
        return {}


def main(args):
    """Main function for optimized demo."""
    print("="*60)
    print("Optimized Facial Expression Recognition Demo")
    print("="*60)

    # Load configuration
    config = load_config(args.config, args.preset)

    # Initialize performance optimizer
    print("\nInitializing performance optimizer...")
    perf_config = {
        'use_frame_skipping': config.get('frame_processing', {}).get('frame_skipping', {}).get('enabled', True),
        'target_fps': config.get('frame_processing', {}).get('target_fps', 30),
        'min_skip': config.get('frame_processing', {}).get('frame_skipping', {}).get('min_skip', 0),
        'max_skip': config.get('frame_processing', {}).get('frame_skipping', {}).get('max_skip', 3),
        'use_gpu': config.get('gpu', {}).get('enabled', True),
        'gpu_memory_limit': config.get('gpu', {}).get('memory_limit'),
        'gpu_allow_growth': config.get('gpu', {}).get('allow_growth', True),
        'use_mixed_precision': config.get('gpu', {}).get('mixed_precision', False),
        'use_batch_processing': config.get('model', {}).get('batch_processing', {}).get('enabled', False),
        'batch_size': config.get('model', {}).get('batch_processing', {}).get('batch_size', 8),
        'batch_timeout': config.get('model', {}).get('batch_processing', {}).get('timeout_ms', 50) / 1000,
        'use_threaded_stream': config.get('threading', {}).get('threaded_stream', True),
        'use_thread_pool': config.get('threading', {}).get('thread_pool', {}).get('enabled', False),
        'num_threads': config.get('threading', {}).get('thread_pool', {}).get('num_threads', 4),
        'cache_size': config.get('memory', {}).get('frame_cache_size', 128)
    }

    optimizer = PerformanceOptimizer(perf_config)

    # Initialize monitoring system
    print("\nInitializing monitoring system...")
    monitoring_config = {
        'history_size': config.get('monitoring', {}).get('history_size', 1000),
        'monitoring_interval': config.get('monitoring', {}).get('update_interval', 1.0),
        'confidence_window': config.get('monitoring', {}).get('confidence_window', 1000)
    }

    monitor = MonitoringSystem(monitoring_config)
    if config.get('monitoring', {}).get('enabled', True):
        monitor.start_monitoring()

    # Initialize profiler (if enabled)
    profiler = None
    if config.get('profiling', {}).get('enabled', False):
        print("\nInitializing profiler...")
        profiler = get_profiler()
        if config.get('profiling', {}).get('cpu_profiling', False):
            profiler.start_cpu_profiling()

    # Initialize face detector
    print("\nInitializing face detector...")
    face_method = config.get('face_detection', {}).get('method', 'haar')
    face_confidence = config.get('face_detection', {}).get('confidence_threshold', 0.5)
    face_detector = FaceDetector(confidence_threshold=face_confidence, method=face_method)

    # Initialize optimized expression classifier
    print("\nInitializing optimized expression classifier...")
    model_path = os.path.join("models", "trained", "expression_model.keras")

    classifier = OptimizedExpressionClassifier(
        model_path=model_path,
        confidence_threshold=config.get('model', {}).get('confidence_threshold', 0.4),
        use_quantization=config.get('model', {}).get('quantization', {}).get('enabled', False),
        enable_caching=config.get('model', {}).get('caching', {}).get('enabled', True),
        cache_size=config.get('model', {}).get('caching', {}).get('cache_size', 256)
    )

    # Create optimized video stream
    print("\nStarting video stream...")
    video_stream = optimizer.create_video_stream(src=args.camera)

    # Smoothing parameters
    use_smoothing = config.get('smoothing', {}).get('enabled', True)
    smoothing_factor = config.get('smoothing', {}).get('factor', 0.3)
    prev_probs = None

    # Temporal consistency
    use_temporal = config.get('smoothing', {}).get('temporal_consistency', {}).get('enabled', True)
    temporal_window = config.get('smoothing', {}).get('temporal_consistency', {}).get('window_size', 5)
    prev_expressions = []

    print("\n" + "="*60)
    print("Demo started! Press 'q' to quit, 's' to save metrics")
    print("="*60 + "\n")

    frame_count = 0
    detection_times = []
    recognition_times = []

    try:
        while True:
            # Read frame
            ret, frame = video_stream.read()
            if not ret:
                print("Failed to read frame")
                break

            frame_start_time = time.perf_counter()

            # Check if frame should be processed
            current_fps = optimizer.fps_counter.get_fps()
            if not optimizer.should_process_frame(current_fps):
                # Display frame without processing
                cv2.imshow("Optimized Facial Expression Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # Detect faces
            if profiler:
                with profiler.profile_section('face_detection'):
                    detection_start = time.perf_counter()
                    faces = face_detector.detect(frame)
                    detection_time = (time.perf_counter() - detection_start) * 1000
            else:
                detection_start = time.perf_counter()
                faces = face_detector.detect(frame)
                detection_time = (time.perf_counter() - detection_start) * 1000

            detection_times.append(detection_time)

            # Process each detected face
            results = []
            recognition_start = time.perf_counter()

            for face_box in faces:
                x, y, w, h = face_box
                face_roi = frame[y:y+h, x:x+w]

                if face_roi.size == 0:
                    continue

                # Classify expression
                if profiler:
                    with profiler.profile_section('emotion_recognition'):
                        expression, probabilities = classifier.predict(face_roi, apply_correction=True)
                else:
                    expression, probabilities = classifier.predict(face_roi, apply_correction=True)

                # Apply smoothing
                if use_smoothing and prev_probs is not None:
                    for emotion in probabilities:
                        probabilities[emotion] = smoothing_factor * probabilities[emotion] + \
                                               (1 - smoothing_factor) * prev_probs.get(emotion, 0)

                    # Renormalize
                    total = sum(probabilities.values())
                    if total > 0:
                        probabilities = {e: p/total for e, p in probabilities.items()}

                    # Update expression based on smoothed probabilities
                    if expression != "uncertain":
                        new_expression = max(probabilities, key=probabilities.get)

                        # Temporal consistency
                        if use_temporal:
                            prev_expressions.append(new_expression)
                            if len(prev_expressions) > temporal_window:
                                prev_expressions.pop(0)

                            # Majority vote
                            from collections import Counter
                            expression_counts = Counter(prev_expressions)
                            expression = expression_counts.most_common(1)[0][0]

                prev_probs = probabilities.copy()

                # Record prediction in monitoring system
                confidence = probabilities.get(expression, 0)
                monitor.record_prediction(expression, confidence, probabilities)

                # Store results
                results.append({
                    'box': face_box,
                    'expression': expression,
                    'probabilities': probabilities
                })

            recognition_time = (time.perf_counter() - recognition_start) * 1000
            recognition_times.append(recognition_time)

            # Draw results on frame
            output_frame = draw_results(frame, results)

            # Calculate metrics
            frame_time = (time.perf_counter() - frame_start_time) * 1000
            fps = optimizer.update_fps()
            latency = frame_time

            # Record performance metrics
            monitor.record_frame_processing(
                fps=fps,
                latency_ms=latency,
                frame_time_ms=frame_time,
                detection_time_ms=detection_time,
                recognition_time_ms=recognition_time,
                num_faces=len(results)
            )

            # Display metrics on frame
            cv2.putText(output_frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(output_frame, f"Latency: {latency:.1f}ms", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(output_frame, f"Faces: {len(results)}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Display cache stats if available
            if classifier.enable_caching:
                cache_stats = classifier.get_cache_stats()
                if cache_stats:
                    cv2.putText(output_frame, f"Cache: {cache_stats['hit_rate']:.1%}", (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Display frame
            cv2.imshow("Optimized Facial Expression Recognition", output_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save metrics
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                monitor.export_metrics(f"metrics_{timestamp}.json")
                print(f"Metrics saved to metrics_{timestamp}.json")

            # Periodic cleanup
            frame_count += 1
            optimizer.periodic_cleanup()

            # Print summary every 100 frames
            if frame_count % 100 == 0:
                print(f"\nFrame {frame_count}:")
                print(f"  FPS: {fps:.1f}")
                print(f"  Avg Detection Time: {np.mean(detection_times[-30:]):.1f}ms")
                print(f"  Avg Recognition Time: {np.mean(recognition_times[-30:]):.1f}ms")
                if classifier.enable_caching:
                    cache_stats = classifier.get_cache_stats()
                    print(f"  Cache Hit Rate: {cache_stats['hit_rate']:.1%}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Cleanup
        print("\nCleaning up...")

        if hasattr(video_stream, 'stop'):
            video_stream.stop()
        else:
            video_stream.release()

        cv2.destroyAllWindows()

        # Stop monitoring
        monitor.stop_monitoring()

        # Print final summary
        print("\n" + "="*60)
        print("PERFORMANCE SUMMARY")
        print("="*60)
        monitor.print_summary()

        # Print profiling results if enabled
        if profiler:
            if config.get('profiling', {}).get('cpu_profiling', False):
                profiler.stop_cpu_profiling()

            profiler.print_comprehensive_report()

            # Export profiling results
            if config.get('profiling', {}).get('export', {}).get('enabled', False):
                output_dir = config.get('profiling', {}).get('export', {}).get('output_dir', 'profiling_results')
                os.makedirs(output_dir, exist_ok=True)
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                profiler.export_reports(os.path.join(output_dir, f"profile_{timestamp}"))

        print("\nDemo ended")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Optimized Facial Expression Recognition Demo')
    parser.add_argument('--config', type=str, default='config/performance_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--preset', type=str, choices=['balanced', 'high_performance', 'high_quality', 'low_resource'],
                       help='Configuration preset to use')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index (default: 0)')
    parser.add_argument('--no-monitor', action='store_true',
                       help='Disable monitoring system')
    parser.add_argument('--profile', action='store_true',
                       help='Enable profiling')

    args = parser.parse_args()

    main(args)
