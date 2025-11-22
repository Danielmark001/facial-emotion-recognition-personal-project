#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Multi-Agent System Demo for Facial Emotion Recognition

This script demonstrates the comprehensive multi-agent system for facial emotion recognition,
featuring specialized agents for detection, classification, correction, and temporal smoothing.
"""

import cv2
import numpy as np
import yaml
import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from agents import OrchestratorAgent


def load_config(config_path: str = 'agents/config.yaml') -> dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Loaded configuration from {config_path}")
        return config
    except FileNotFoundError:
        print(f"Warning: Config file {config_path} not found, using defaults")
        return {}
    except Exception as e:
        print(f"Error loading config: {e}, using defaults")
        return {}


def draw_results(image: np.ndarray, results: dict) -> np.ndarray:
    """
    Draw detection and classification results on image.

    Args:
        image: Input image
        results: Results from orchestrator

    Returns:
        Image with annotations
    """
    annotated = image.copy()

    if not results.get('success'):
        cv2.putText(annotated, f"Error: {results.get('error', 'Unknown')}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return annotated

    faces = results.get('face_boxes', [])
    predictions = results.get('predictions', [])

    # Define emotion colors
    emotion_colors = {
        'angry': (0, 0, 255),      # Red
        'disgust': (0, 128, 128),  # Teal
        'fear': (128, 0, 128),     # Purple
        'happy': (0, 255, 0),      # Green
        'sad': (255, 0, 0),        # Blue
        'surprise': (0, 255, 255), # Yellow
        'neutral': (128, 128, 128) # Gray
    }

    # Draw each face and its prediction
    for i, (face_box, prediction) in enumerate(zip(faces, predictions)):
        x, y, w, h = face_box

        emotion = prediction.get('emotion', 'unknown')
        confidence = prediction.get('confidence', 0.0)
        color = emotion_colors.get(emotion, (255, 255, 255))

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

        # Prepare label
        label = f"{emotion}: {confidence:.2%}"

        # Add additional info if available
        if prediction.get('has_smile'):
            label += " [SMILE]"
        if prediction.get('has_glasses'):
            label += " [GLASSES]"
        if prediction.get('bias_corrected'):
            label += " [BC]"
        if prediction.get('temporally_smoothed'):
            label += " [TS]"

        # Draw label background
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x, y - 25), (x + label_size[0], y), color, -1)

        # Draw label text
        cv2.putText(annotated, label, (x, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw probability bar
        bar_width = w
        bar_height = 10
        bar_y = y + h + 5

        # Draw probabilities for top 3 emotions
        probabilities = prediction.get('probabilities', {})
        sorted_emotions = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:3]

        for j, (emo, prob) in enumerate(sorted_emotions):
            bar_color = emotion_colors.get(emo, (255, 255, 255))
            bar_filled = int(bar_width * prob)

            # Draw bar
            cv2.rectangle(annotated,
                        (x, bar_y + j * (bar_height + 2)),
                        (x + bar_filled, bar_y + j * (bar_height + 2) + bar_height),
                        bar_color, -1)

            # Draw bar outline
            cv2.rectangle(annotated,
                        (x, bar_y + j * (bar_height + 2)),
                        (x + bar_width, bar_y + j * (bar_height + 2) + bar_height),
                        (255, 255, 255), 1)

            # Draw emotion label
            cv2.putText(annotated, f"{emo[:3]}", (x + bar_width + 5, bar_y + j * (bar_height + 2) + 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, bar_color, 1)

    # Draw statistics
    stats_y = 30
    stats = results.get('pipeline_stats', {})
    processing_time = results.get('processing_time', 0)

    cv2.putText(annotated, f"Faces: {results.get('faces_detected', 0)}",
               (10, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(annotated, f"Time: {processing_time*1000:.1f}ms",
               (10, stats_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return annotated


def run_image_demo(orchestrator: OrchestratorAgent, image_path: str):
    """
    Run demo on a single image.

    Args:
        orchestrator: OrchestratorAgent instance
        image_path: Path to image file
    """
    print(f"\nProcessing image: {image_path}")

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return

    # Process image
    results = orchestrator.process({'image': image})

    # Draw results
    annotated = draw_results(image, results)

    # Display results
    cv2.imshow('Multi-Agent Emotion Recognition', annotated)
    cv2.waitKey(0)

    # Print detailed results
    print("\nResults:")
    print(f"  Faces detected: {results.get('faces_detected', 0)}")
    print(f"  Processing time: {results.get('processing_time', 0)*1000:.2f}ms")

    for i, pred in enumerate(results.get('predictions', [])):
        print(f"\n  Face {i+1}:")
        print(f"    Emotion: {pred.get('emotion', 'unknown')}")
        print(f"    Confidence: {pred.get('confidence', 0):.2%}")
        print(f"    Top probabilities:")
        probs = pred.get('probabilities', {})
        for emotion, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]:
            print(f"      {emotion}: {prob:.2%}")


def run_webcam_demo(orchestrator: OrchestratorAgent, camera_id: int = 0):
    """
    Run demo with webcam feed.

    Args:
        orchestrator: OrchestratorAgent instance
        camera_id: Camera device ID
    """
    print(f"\nStarting webcam demo (camera {camera_id})")
    print("Press 'q' to quit, 's' to save screenshot")

    # Open webcam
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_id}")
        return

    frame_count = 0
    screenshot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame")
            break

        frame_count += 1

        # Process frame
        results = orchestrator.process({
            'image': frame,
            'face_ids': list(range(10))  # Track up to 10 faces
        })

        # Draw results
        annotated = draw_results(frame, results)

        # Add frame counter
        cv2.putText(annotated, f"Frame: {frame_count}", (10, annotated.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Display
        cv2.imshow('Multi-Agent Emotion Recognition - Webcam', annotated)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save screenshot
            filename = f"screenshot_{screenshot_count:03d}.jpg"
            cv2.imwrite(filename, annotated)
            print(f"Saved screenshot: {filename}")
            screenshot_count += 1

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    print(f"\nProcessed {frame_count} frames")


def run_video_demo(orchestrator: OrchestratorAgent, video_path: str):
    """
    Run demo on a video file.

    Args:
        orchestrator: OrchestratorAgent instance
        video_path: Path to video file
    """
    print(f"\nProcessing video: {video_path}")
    print("Press 'q' to quit, 'p' to pause/resume")

    # Open video
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    frame_count = 0
    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video")
                break

            frame_count += 1

            # Process frame
            results = orchestrator.process({
                'image': frame,
                'face_ids': list(range(10))
            })

            # Draw results
            annotated = draw_results(frame, results)

            # Add frame counter
            cv2.putText(annotated, f"Frame: {frame_count}", (10, annotated.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Display
        cv2.imshow('Multi-Agent Emotion Recognition - Video', annotated)

        # Handle keyboard input
        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("Paused" if paused else "Resumed")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    print(f"\nProcessed {frame_count} frames")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Multi-Agent Facial Emotion Recognition Demo'
    )
    parser.add_argument(
        '--mode',
        choices=['image', 'webcam', 'video'],
        default='webcam',
        help='Demo mode'
    )
    parser.add_argument(
        '--input',
        type=str,
        help='Input file path (for image or video mode)'
    )
    parser.add_argument(
        '--camera',
        type=int,
        default=0,
        help='Camera device ID for webcam mode'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='agents/config.yaml',
        help='Path to configuration file'
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Initialize orchestrator
    print("\nInitializing Multi-Agent System...")
    orchestrator = OrchestratorAgent(config=config)

    print("\nAgent Status:")
    status = orchestrator.get_agent_status()
    print(f"  Detection agents: {len(status['detection_agents'])}")
    print(f"  Classification agents: {len(status['classification_agents'])}")
    print(f"  Correction agents: {len(status['correction_agents'])}")
    print(f"  Temporal smoothing: {'enabled' if 'temporal_agent' in status else 'disabled'}")

    # Run appropriate demo
    try:
        if args.mode == 'image':
            if not args.input:
                print("Error: --input required for image mode")
                return
            run_image_demo(orchestrator, args.input)

        elif args.mode == 'webcam':
            run_webcam_demo(orchestrator, args.camera)

        elif args.mode == 'video':
            if not args.input:
                print("Error: --input required for video mode")
                return
            run_video_demo(orchestrator, args.input)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        cv2.destroyAllWindows()
        print("\nDemo complete!")


if __name__ == '__main__':
    main()
