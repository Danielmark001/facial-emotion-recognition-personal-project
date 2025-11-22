#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Temporal Agent for smoothing emotion predictions over time.

This module provides an agent that maintains temporal consistency in
emotion recognition by smoothing predictions across video frames.
"""

import numpy as np
from typing import Dict, Any, List, Deque
from collections import deque
from .base_agent import BaseAgent, AgentType


EXPRESSION_LABELS = [
    'angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'
]


class TemporalAgent(BaseAgent):
    """
    Agent for temporal smoothing of emotion predictions.

    Maintains a history of predictions and smooths them using various methods:
    - Moving average
    - Exponential smoothing
    - Median filtering
    """

    def __init__(self, agent_id: str = "temporal_agent", config: Dict = None):
        """
        Initialize temporal agent.

        Args:
            agent_id: Unique identifier
            config: Configuration dictionary
        """
        super().__init__(agent_id, AgentType.TEMPORAL, config)

        # Smoothing parameters
        self.window_size = self.config.get('window_size', 5)
        self.smoothing_method = self.config.get('smoothing_method', 'moving_average')
        self.alpha = self.config.get('alpha', 0.3)  # For exponential smoothing

        # History buffer for each tracked face
        self.history = {}  # face_id -> deque of predictions

        # Maximum number of faces to track
        self.max_tracked_faces = self.config.get('max_tracked_faces', 10)

        self.logger.info(f"Temporal agent initialized with {self.smoothing_method} method")

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply temporal smoothing to predictions.

        Args:
            data: Dictionary with 'predictions' and optional 'face_ids'

        Returns:
            Dictionary with smoothed predictions
        """
        try:
            predictions = data.get('predictions', [])

            if not predictions:
                return {'error': 'No predictions provided'}

            # Get face IDs (or create default ones)
            face_ids = data.get('face_ids', list(range(len(predictions))))

            # Smooth predictions for each face
            smoothed_predictions = []

            for face_id, prediction in zip(face_ids, predictions):
                smoothed_pred = self._smooth_prediction(face_id, prediction)
                smoothed_predictions.append(smoothed_pred)

            # Update state
            self.state['last_action'] = 'temporal_smoothing'
            self.state['tracked_faces'] = len(self.history)
            self.state['smoothing_method'] = self.smoothing_method

            return {
                'predictions': smoothed_predictions,
                'agent_id': self.agent_id,
                'tracked_faces': len(self.history),
                'success': True
            }

        except Exception as e:
            self.logger.error(f"Temporal smoothing failed: {e}")
            self.state['error_count'] += 1
            return {'error': str(e), 'success': False}

    def _smooth_prediction(self, face_id: int, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Smooth a single prediction using history.

        Args:
            face_id: Identifier for the face
            prediction: Current prediction

        Returns:
            Smoothed prediction
        """
        # Initialize history for new faces
        if face_id not in self.history:
            self.history[face_id] = deque(maxlen=self.window_size)

            # Cleanup old faces if we exceed max tracked
            if len(self.history) > self.max_tracked_faces:
                # Remove oldest face
                oldest_face = min(self.history.keys())
                del self.history[oldest_face]

        # Add current prediction to history
        self.history[face_id].append(prediction)

        # Apply smoothing
        if self.smoothing_method == 'moving_average':
            smoothed = self._moving_average(face_id)
        elif self.smoothing_method == 'exponential':
            smoothed = self._exponential_smoothing(face_id)
        elif self.smoothing_method == 'median':
            smoothed = self._median_filtering(face_id)
        else:
            self.logger.warning(f"Unknown smoothing method: {self.smoothing_method}")
            smoothed = prediction

        smoothed['temporally_smoothed'] = True
        smoothed['history_length'] = len(self.history[face_id])

        return smoothed

    def _moving_average(self, face_id: int) -> Dict[str, Any]:
        """
        Apply moving average smoothing.

        Args:
            face_id: Face identifier

        Returns:
            Smoothed prediction
        """
        history = self.history[face_id]

        # Average probabilities across history
        avg_probs = {emotion: [] for emotion in EXPRESSION_LABELS}

        for pred in history:
            probs = pred.get('probabilities', {})
            for emotion in EXPRESSION_LABELS:
                avg_probs[emotion].append(probs.get(emotion, 0))

        # Compute mean for each emotion
        smoothed_probs = {
            emotion: float(np.mean(values))
            for emotion, values in avg_probs.items()
        }

        # Get dominant emotion
        emotion = max(smoothed_probs, key=smoothed_probs.get)
        confidence = smoothed_probs[emotion]

        return {
            'emotion': emotion,
            'confidence': confidence,
            'probabilities': smoothed_probs
        }

    def _exponential_smoothing(self, face_id: int) -> Dict[str, Any]:
        """
        Apply exponential smoothing (gives more weight to recent predictions).

        Args:
            face_id: Face identifier

        Returns:
            Smoothed prediction
        """
        history = self.history[face_id]

        if len(history) == 1:
            return history[0]

        # Initialize with oldest prediction
        smoothed_probs = history[0].get('probabilities', {}).copy()

        # Apply exponential smoothing
        for pred in list(history)[1:]:
            probs = pred.get('probabilities', {})

            for emotion in EXPRESSION_LABELS:
                old_val = smoothed_probs.get(emotion, 0)
                new_val = probs.get(emotion, 0)

                # Exponential smoothing formula: S_t = α * Y_t + (1-α) * S_(t-1)
                smoothed_probs[emotion] = self.alpha * new_val + (1 - self.alpha) * old_val

        # Normalize
        total = sum(smoothed_probs.values())
        if total > 0:
            smoothed_probs = {e: p/total for e, p in smoothed_probs.items()}

        # Get dominant emotion
        emotion = max(smoothed_probs, key=smoothed_probs.get)
        confidence = smoothed_probs[emotion]

        return {
            'emotion': emotion,
            'confidence': confidence,
            'probabilities': smoothed_probs
        }

    def _median_filtering(self, face_id: int) -> Dict[str, Any]:
        """
        Apply median filtering (robust to outliers).

        Args:
            face_id: Face identifier

        Returns:
            Smoothed prediction
        """
        history = self.history[face_id]

        # Collect probabilities for each emotion
        median_probs = {emotion: [] for emotion in EXPRESSION_LABELS}

        for pred in history:
            probs = pred.get('probabilities', {})
            for emotion in EXPRESSION_LABELS:
                median_probs[emotion].append(probs.get(emotion, 0))

        # Compute median for each emotion
        smoothed_probs = {
            emotion: float(np.median(values))
            for emotion, values in median_probs.items()
        }

        # Normalize
        total = sum(smoothed_probs.values())
        if total > 0:
            smoothed_probs = {e: p/total for e, p in smoothed_probs.items()}

        # Get dominant emotion
        emotion = max(smoothed_probs, key=smoothed_probs.get)
        confidence = smoothed_probs[emotion]

        return {
            'emotion': emotion,
            'confidence': confidence,
            'probabilities': smoothed_probs
        }

    def reset_history(self, face_id: int = None):
        """
        Reset prediction history.

        Args:
            face_id: Specific face to reset, or None to reset all
        """
        if face_id is not None:
            if face_id in self.history:
                del self.history[face_id]
                self.logger.info(f"Reset history for face {face_id}")
        else:
            self.history.clear()
            self.logger.info("Reset all history")

    def get_history(self, face_id: int) -> List[Dict[str, Any]]:
        """
        Get prediction history for a face.

        Args:
            face_id: Face identifier

        Returns:
            List of historical predictions
        """
        return list(self.history.get(face_id, []))

    def configure(self, config: Dict[str, Any]):
        """
        Update agent configuration.

        Args:
            config: New configuration dictionary
        """
        super().configure(config)

        # Update parameters
        if 'window_size' in config:
            self.window_size = config['window_size']
            # Update all history buffers
            for face_id in self.history:
                old_history = list(self.history[face_id])
                self.history[face_id] = deque(old_history, maxlen=self.window_size)

        if 'smoothing_method' in config:
            self.smoothing_method = config['smoothing_method']

        if 'alpha' in config:
            self.alpha = config['alpha']

        self.logger.info(f"Configuration updated: {config}")
