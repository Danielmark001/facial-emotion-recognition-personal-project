#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Orchestrator Agent for coordinating the multi-agent system.

This module provides the main coordination agent that manages all other agents,
coordinates their interactions, and aggregates results.
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from .base_agent import BaseAgent, AgentType, AgentMessage
from .detection_agent import DNNDetectionAgent, HOGDetectionAgent, HaarDetectionAgent
from .classification_agent import ClassificationAgent, EnsembleClassificationAgent
from .correction_agent import GlassesDetectionAgent, SmileDetectionAgent, BiasCorrectAgent
from .temporal_agent import TemporalAgent


class OrchestratorAgent(BaseAgent):
    """
    Main orchestrator agent that coordinates all other agents.

    Manages the complete pipeline:
    1. Face detection (using multiple detection agents in parallel)
    2. Emotion classification (using ensemble of classifiers)
    3. Correction (glasses, smile, bias correction)
    4. Temporal smoothing (for video streams)
    """

    def __init__(self, agent_id: str = "orchestrator", config: Dict = None):
        """
        Initialize orchestrator agent.

        Args:
            agent_id: Unique identifier
            config: Configuration dictionary
        """
        super().__init__(agent_id, AgentType.ORCHESTRATOR, config)

        # Initialize sub-agents
        self.detection_agents = []
        self.classification_agents = []
        self.correction_agents = []
        self.temporal_agent = None

        # Pipeline configuration
        self.use_parallel_detection = self.config.get('use_parallel_detection', True)
        self.detection_voting = self.config.get('detection_voting', 'union')  # 'union' or 'majority'
        self.use_temporal = self.config.get('use_temporal', False)

        # Initialize agents
        self._initialize_agents()

        self.logger.info("Orchestrator initialized with all agents")

    def _initialize_agents(self):
        """Initialize all sub-agents based on configuration."""

        # Detection agents
        detection_config = self.config.get('detection', {})

        if detection_config.get('use_dnn', True):
            self.detection_agents.append(
                DNNDetectionAgent(
                    agent_id='dnn_detector',
                    config=detection_config.get('dnn', {})
                )
            )

        if detection_config.get('use_hog', False):
            self.detection_agents.append(
                HOGDetectionAgent(
                    agent_id='hog_detector',
                    config=detection_config.get('hog', {})
                )
            )

        if detection_config.get('use_haar', False):
            self.detection_agents.append(
                HaarDetectionAgent(
                    agent_id='haar_detector',
                    config=detection_config.get('haar', {})
                )
            )

        # Classification agents
        classification_config = self.config.get('classification', {})

        if classification_config.get('use_ensemble', True):
            self.classification_agents.append(
                EnsembleClassificationAgent(
                    agent_id='ensemble_classifier',
                    config=classification_config.get('ensemble', {})
                )
            )
        else:
            # Single classifier
            classifier = ClassificationAgent(
                agent_id='classifier',
                config=classification_config.get('single', {})
            )
            self.classification_agents.append(classifier)

        # Correction agents
        correction_config = self.config.get('correction', {})

        if correction_config.get('use_glasses_detection', True):
            self.correction_agents.append(
                GlassesDetectionAgent(
                    agent_id='glasses_detector',
                    config=correction_config.get('glasses', {})
                )
            )

        if correction_config.get('use_smile_detection', True):
            self.correction_agents.append(
                SmileDetectionAgent(
                    agent_id='smile_detector',
                    config=correction_config.get('smile', {})
                )
            )

        if correction_config.get('use_bias_correction', True):
            self.correction_agents.append(
                BiasCorrectAgent(
                    agent_id='bias_corrector',
                    config=correction_config.get('bias', {})
                )
            )

        # Temporal agent
        if self.use_temporal:
            temporal_config = self.config.get('temporal', {})
            self.temporal_agent = TemporalAgent(
                agent_id='temporal_agent',
                config=temporal_config
            )

        self.logger.info(f"Initialized {len(self.detection_agents)} detection agents")
        self.logger.info(f"Initialized {len(self.classification_agents)} classification agents")
        self.logger.info(f"Initialized {len(self.correction_agents)} correction agents")
        self.logger.info(f"Temporal smoothing: {'enabled' if self.temporal_agent else 'disabled'}")

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process an image through the complete pipeline.

        Args:
            data: Dictionary containing 'image' key

        Returns:
            Dictionary with complete analysis results
        """
        if 'image' not in data:
            return {'error': 'No image provided', 'success': False}

        image = data['image']
        start_time = time.time()

        try:
            # Step 1: Face Detection
            self.logger.info("Step 1: Face detection")
            detection_result = self._detect_faces(image)

            if not detection_result['success'] or detection_result['count'] == 0:
                return {
                    'success': True,
                    'faces_detected': 0,
                    'predictions': [],
                    'processing_time': time.time() - start_time
                }

            faces = detection_result['faces']
            face_images = self._extract_face_images(image, faces)

            # Step 2: Emotion Classification
            self.logger.info(f"Step 2: Emotion classification for {len(face_images)} faces")
            classification_result = self._classify_emotions(face_images)

            if not classification_result['success']:
                return {
                    'success': False,
                    'error': 'Classification failed',
                    'faces_detected': len(faces),
                    'processing_time': time.time() - start_time
                }

            predictions = classification_result['predictions']

            # Step 3: Apply Corrections
            self.logger.info("Step 3: Applying corrections")
            corrected_predictions = self._apply_corrections(face_images, predictions)

            # Step 4: Temporal Smoothing (if enabled)
            if self.temporal_agent:
                self.logger.info("Step 4: Temporal smoothing")
                temporal_result = self.temporal_agent.process({
                    'predictions': corrected_predictions,
                    'face_ids': data.get('face_ids', list(range(len(corrected_predictions))))
                })
                final_predictions = temporal_result.get('predictions', corrected_predictions)
            else:
                final_predictions = corrected_predictions

            # Prepare final results
            processing_time = time.time() - start_time

            results = {
                'success': True,
                'faces_detected': len(faces),
                'face_boxes': faces,
                'predictions': final_predictions,
                'processing_time': processing_time,
                'pipeline_stats': {
                    'detection_method': detection_result.get('method'),
                    'num_classifiers': len(self.classification_agents),
                    'num_corrections': len(self.correction_agents),
                    'temporal_smoothing': self.temporal_agent is not None
                }
            }

            # Update state
            self.state['last_action'] = 'complete_pipeline'
            self.state['last_processing_time'] = processing_time
            self.state['total_faces_processed'] = self.state.get('total_faces_processed', 0) + len(faces)

            return results

        except Exception as e:
            self.logger.error(f"Pipeline processing failed: {e}")
            self.state['error_count'] += 1
            return {
                'success': False,
                'error': str(e),
                'processing_time': time.time() - start_time
            }

    def _detect_faces(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Run face detection using configured agents.

        Args:
            image: Input image

        Returns:
            Detection results
        """
        if not self.detection_agents:
            return {'success': False, 'error': 'No detection agents available'}

        if self.use_parallel_detection and len(self.detection_agents) > 1:
            # Parallel detection
            results = []

            with ThreadPoolExecutor(max_workers=len(self.detection_agents)) as executor:
                futures = {
                    executor.submit(agent.process, {'image': image}): agent
                    for agent in self.detection_agents
                }

                for future in as_completed(futures):
                    result = future.result()
                    if result.get('success'):
                        results.append(result)

            # Aggregate results
            if self.detection_voting == 'union':
                faces = self._union_detections(results)
            else:
                faces = self._majority_vote_detections(results)

            return {
                'success': True,
                'faces': faces,
                'count': len(faces),
                'method': 'parallel_ensemble'
            }
        else:
            # Use first detection agent only
            return self.detection_agents[0].process({'image': image})

    def _union_detections(self, results: List[Dict]) -> List:
        """
        Combine detections from multiple agents using union (non-maximum suppression).

        Args:
            results: List of detection results

        Returns:
            Combined list of face boxes
        """
        all_faces = []

        for result in results:
            all_faces.extend(result.get('faces', []))

        if not all_faces:
            return []

        # Apply non-maximum suppression to remove duplicates
        faces = self._non_maximum_suppression(all_faces)

        return faces

    def _majority_vote_detections(self, results: List[Dict]) -> List:
        """
        Combine detections using majority voting.

        Args:
            results: List of detection results

        Returns:
            List of faces detected by majority of agents
        """
        # Simple implementation: return faces from the agent with most detections
        if not results:
            return []

        best_result = max(results, key=lambda x: x.get('count', 0))
        return best_result.get('faces', [])

    def _non_maximum_suppression(self, boxes: List, overlap_threshold: float = 0.3) -> List:
        """
        Apply non-maximum suppression to remove overlapping boxes.

        Args:
            boxes: List of bounding boxes (x, y, w, h)
            overlap_threshold: IoU threshold for suppression

        Returns:
            Filtered list of boxes
        """
        if not boxes:
            return []

        boxes = np.array(boxes)

        # Get coordinates
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]

        # Calculate areas
        areas = boxes[:, 2] * boxes[:, 3]

        # Sort by area (larger boxes first)
        indices = np.argsort(areas)[::-1]

        keep = []

        while len(indices) > 0:
            i = indices[0]
            keep.append(i)

            # Calculate IoU with remaining boxes
            xx1 = np.maximum(x1[i], x1[indices[1:]])
            yy1 = np.maximum(y1[i], y1[indices[1:]])
            xx2 = np.minimum(x2[i], x2[indices[1:]])
            yy2 = np.minimum(y2[i], y2[indices[1:]])

            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)

            overlap = (w * h) / areas[indices[1:]]

            # Remove overlapping boxes
            indices = indices[1:][overlap < overlap_threshold]

        return [tuple(boxes[i]) for i in keep]

    def _extract_face_images(self, image: np.ndarray, faces: List) -> List[np.ndarray]:
        """
        Extract face regions from image.

        Args:
            image: Full image
            faces: List of face bounding boxes

        Returns:
            List of face images
        """
        face_images = []

        for x, y, w, h in faces:
            # Ensure coordinates are within image bounds
            x, y = max(0, x), max(0, y)
            x2, y2 = min(image.shape[1], x + w), min(image.shape[0], y + h)

            face_img = image[y:y2, x:x2]
            face_images.append(face_img)

        return face_images

    def _classify_emotions(self, face_images: List[np.ndarray]) -> Dict[str, Any]:
        """
        Classify emotions for face images.

        Args:
            face_images: List of face images

        Returns:
            Classification results
        """
        if not self.classification_agents:
            return {'success': False, 'error': 'No classification agents available'}

        # Use first (or ensemble) classifier
        classifier = self.classification_agents[0]

        return classifier.process({'faces': face_images})

    def _apply_corrections(self, face_images: List[np.ndarray],
                          predictions: List[Dict]) -> List[Dict]:
        """
        Apply all correction agents sequentially.

        Args:
            face_images: List of face images
            predictions: Current predictions

        Returns:
            Corrected predictions
        """
        corrected = predictions

        for correction_agent in self.correction_agents:
            result = correction_agent.process({
                'faces': face_images,
                'predictions': corrected
            })

            if result.get('success'):
                corrected = result.get('predictions', corrected)

        return corrected

    def reset(self):
        """Reset all agents and orchestrator state."""
        super().reset()

        # Reset temporal agent if exists
        if self.temporal_agent:
            self.temporal_agent.reset_history()

        self.logger.info("All agents reset")

    def get_agent_status(self) -> Dict[str, Any]:
        """
        Get status of all managed agents.

        Returns:
            Dictionary with status of all agents
        """
        status = {
            'orchestrator': self.get_status(),
            'detection_agents': [agent.get_status() for agent in self.detection_agents],
            'classification_agents': [agent.get_status() for agent in self.classification_agents],
            'correction_agents': [agent.get_status() for agent in self.correction_agents],
        }

        if self.temporal_agent:
            status['temporal_agent'] = self.temporal_agent.get_status()

        return status
