#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Correction Agent implementations for bias mitigation and attribute detection.

This module provides specialized agents for:
- Glasses detection
- Smile detection
- Bias correction and mitigation
"""

import cv2
import numpy as np
from typing import Dict, Any, List
from .base_agent import BaseAgent, AgentType


EXPRESSION_LABELS = [
    'angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'
]


class CorrectionAgent(BaseAgent):
    """
    Base class for correction agents.

    Provides functionality for detecting attributes and adjusting predictions.
    """

    def __init__(self, agent_id: str, config: Dict = None):
        """
        Initialize correction agent.

        Args:
            agent_id: Unique identifier
            config: Configuration dictionary
        """
        super().__init__(agent_id, AgentType.CORRECTION, config)


class GlassesDetectionAgent(CorrectionAgent):
    """
    Agent for detecting glasses in face images.

    Uses edge detection and pattern matching to identify glasses.
    """

    def __init__(self, agent_id: str = "glasses_detector", config: Dict = None):
        """
        Initialize glasses detection agent.

        Args:
            agent_id: Unique identifier
            config: Configuration dictionary
        """
        super().__init__(agent_id, config)

        # Load glasses cascade if available
        self.cascade = None
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
            self.cascade = cv2.CascadeClassifier(cascade_path)
            self.logger.info("Glasses cascade loaded")
        except Exception as e:
            self.logger.warning(f"Could not load glasses cascade: {e}")

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect glasses in face images.

        Args:
            data: Dictionary with 'face_image' or 'faces' and optional 'predictions'

        Returns:
            Dictionary with glasses detection results and adjusted predictions
        """
        try:
            # Handle single or multiple faces
            if 'face_image' in data:
                faces = [data['face_image']]
            elif 'faces' in data:
                faces = data['faces']
            else:
                return {'error': 'No face images provided'}

            # Detect glasses for each face
            glasses_detected = [self._detect_glasses(face) for face in faces]

            # Adjust predictions if provided
            predictions = data.get('predictions', [])
            adjusted_predictions = self._adjust_predictions(predictions, glasses_detected)

            # Update state
            self.state['last_action'] = 'glasses_detection'
            self.state['glasses_count'] = sum(glasses_detected)

            return {
                'glasses_detected': glasses_detected,
                'predictions': adjusted_predictions,
                'agent_id': self.agent_id,
                'success': True
            }

        except Exception as e:
            self.logger.error(f"Glasses detection failed: {e}")
            self.state['error_count'] += 1
            return {'error': str(e), 'success': False}

    def _detect_glasses(self, face_image: np.ndarray) -> bool:
        """
        Detect if glasses are present in a face image.

        Args:
            face_image: Face image array

        Returns:
            True if glasses detected, False otherwise
        """
        # Convert to grayscale
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image

        # Method 1: Use Haar Cascade if available
        if self.cascade and not self.cascade.empty():
            glasses = self.cascade.detectMultiScale(gray, 1.1, 5)
            if len(glasses) > 0:
                return True

        # Method 2: Edge detection in upper face region
        h, w = gray.shape[:2]
        upper_face = gray[int(h*0.2):int(h*0.6), :]

        # Apply Canny edge detection
        edges = cv2.Canny(upper_face, 50, 150)

        # Count edge pixels (glasses have many edges)
        edge_density = np.sum(edges > 0) / (upper_face.shape[0] * upper_face.shape[1])

        # Threshold for glasses detection
        threshold = self.config.get('edge_threshold', 0.05)

        return edge_density > threshold

    def _adjust_predictions(self, predictions: List[Dict], glasses_detected: List[bool]) -> List[Dict]:
        """
        Adjust emotion predictions based on glasses detection.

        Args:
            predictions: List of emotion predictions
            glasses_detected: List of boolean flags for glasses

        Returns:
            Adjusted predictions
        """
        if not predictions or len(predictions) != len(glasses_detected):
            return predictions

        adjusted = []
        boost_factor = self.config.get('confidence_boost', 1.05)

        for pred, has_glasses in zip(predictions, glasses_detected):
            adjusted_pred = pred.copy()

            if has_glasses:
                # Slightly boost confidence for emotions typically visible with glasses
                # (eyes are less visible, so rely more on other features)
                adjusted_pred['has_glasses'] = True
                adjusted_pred['confidence'] = min(1.0, pred['confidence'] * boost_factor)

            adjusted.append(adjusted_pred)

        return adjusted


class SmileDetectionAgent(CorrectionAgent):
    """
    Agent for detecting smiles in face images.

    Helps distinguish between happy and other emotions.
    """

    def __init__(self, agent_id: str = "smile_detector", config: Dict = None):
        """
        Initialize smile detection agent.

        Args:
            agent_id: Unique identifier
            config: Configuration dictionary
        """
        super().__init__(agent_id, config)

        # Load smile cascade
        self.cascade = None
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_smile.xml"
            self.cascade = cv2.CascadeClassifier(cascade_path)
            self.logger.info("Smile cascade loaded")
        except Exception as e:
            self.logger.warning(f"Could not load smile cascade: {e}")

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect smiles in face images.

        Args:
            data: Dictionary with 'face_image' or 'faces' and optional 'predictions'

        Returns:
            Dictionary with smile detection results and adjusted predictions
        """
        try:
            # Handle single or multiple faces
            if 'face_image' in data:
                faces = [data['face_image']]
            elif 'faces' in data:
                faces = data['faces']
            else:
                return {'error': 'No face images provided'}

            # Detect smiles
            smiles_detected = [self._detect_smile(face) for face in faces]

            # Adjust predictions if provided
            predictions = data.get('predictions', [])
            adjusted_predictions = self._adjust_predictions(predictions, smiles_detected)

            # Update state
            self.state['last_action'] = 'smile_detection'
            self.state['smiles_count'] = sum(smiles_detected)

            return {
                'smiles_detected': smiles_detected,
                'predictions': adjusted_predictions,
                'agent_id': self.agent_id,
                'success': True
            }

        except Exception as e:
            self.logger.error(f"Smile detection failed: {e}")
            self.state['error_count'] += 1
            return {'error': str(e), 'success': False}

    def _detect_smile(self, face_image: np.ndarray) -> bool:
        """
        Detect if a smile is present in a face image.

        Args:
            face_image: Face image array

        Returns:
            True if smile detected, False otherwise
        """
        # Convert to grayscale
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image

        # Method 1: Use Haar Cascade
        if self.cascade and not self.cascade.empty():
            h, w = gray.shape[:2]
            # Focus on lower half of face where mouth is
            lower_face = gray[int(h*0.5):, :]

            smiles = self.cascade.detectMultiScale(
                lower_face,
                scaleFactor=1.1,
                minNeighbors=self.config.get('min_neighbors', 20),
                minSize=(int(w*0.3), int(h*0.15))
            )

            if len(smiles) > 0:
                return True

        # Method 2: Analyze mouth region brightness
        h, w = gray.shape[:2]
        mouth_region = gray[int(h*0.6):int(h*0.9), int(w*0.2):int(w*0.8)]

        # Smiles tend to show teeth (brighter)
        brightness = np.mean(mouth_region)
        threshold = self.config.get('brightness_threshold', 120)

        return brightness > threshold

    def _adjust_predictions(self, predictions: List[Dict], smiles_detected: List[bool]) -> List[Dict]:
        """
        Adjust emotion predictions based on smile detection.

        Args:
            predictions: List of emotion predictions
            smiles_detected: List of boolean flags for smiles

        Returns:
            Adjusted predictions
        """
        if not predictions or len(predictions) != len(smiles_detected):
            return predictions

        adjusted = []
        happy_boost = self.config.get('happy_boost', 0.1)

        for pred, has_smile in zip(predictions, smiles_detected):
            adjusted_pred = pred.copy()

            if has_smile:
                # Boost happy emotion probability
                probs = adjusted_pred.get('probabilities', {}).copy()

                if 'happy' in probs:
                    # Increase happy probability
                    old_happy = probs['happy']
                    probs['happy'] = min(1.0, old_happy + happy_boost)

                    # Normalize other probabilities
                    total_other = sum(p for e, p in probs.items() if e != 'happy')
                    if total_other > 0:
                        scale = (1.0 - probs['happy']) / total_other
                        for emotion in probs:
                            if emotion != 'happy':
                                probs[emotion] *= scale

                    adjusted_pred['probabilities'] = probs
                    adjusted_pred['emotion'] = max(probs, key=probs.get)
                    adjusted_pred['confidence'] = probs[adjusted_pred['emotion']]

                adjusted_pred['has_smile'] = True

            adjusted.append(adjusted_pred)

        return adjusted


class BiasCorrectAgent(CorrectionAgent):
    """
    Agent for detecting and correcting bias in emotion predictions.

    Addresses common biases in emotion recognition systems.
    """

    def __init__(self, agent_id: str = "bias_corrector", config: Dict = None):
        """
        Initialize bias correction agent.

        Args:
            agent_id: Unique identifier
            config: Configuration dictionary
        """
        super().__init__(agent_id, config)

        # Load bias correction parameters
        self.emotion_priors = self.config.get('emotion_priors', {
            'neutral': 0.3,  # Neutral is often more common
            'happy': 0.2,
            'sad': 0.15,
            'angry': 0.1,
            'surprise': 0.1,
            'fear': 0.08,
            'disgust': 0.07
        })

        self.confidence_threshold = self.config.get('confidence_threshold', 0.6)

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply bias correction to emotion predictions.

        Args:
            data: Dictionary with 'predictions'

        Returns:
            Dictionary with corrected predictions
        """
        try:
            predictions = data.get('predictions', [])

            if not predictions:
                return {'error': 'No predictions provided'}

            # Apply bias correction
            corrected_predictions = [
                self._correct_bias(pred) for pred in predictions
            ]

            # Update state
            self.state['last_action'] = 'bias_correction'
            self.state['corrections_made'] = sum(
                1 for orig, corr in zip(predictions, corrected_predictions)
                if orig.get('emotion') != corr.get('emotion')
            )

            return {
                'predictions': corrected_predictions,
                'agent_id': self.agent_id,
                'success': True
            }

        except Exception as e:
            self.logger.error(f"Bias correction failed: {e}")
            self.state['error_count'] += 1
            return {'error': str(e), 'success': False}

    def _correct_bias(self, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply bias correction to a single prediction.

        Args:
            prediction: Original prediction dictionary

        Returns:
            Corrected prediction
        """
        corrected = prediction.copy()
        probs = prediction.get('probabilities', {}).copy()

        # If confidence is low, apply stronger correction
        confidence = prediction.get('confidence', 0)

        if confidence < self.confidence_threshold:
            # Apply Bayesian update with priors
            corrected_probs = {}
            total = 0

            for emotion in EXPRESSION_LABELS:
                prior = self.emotion_priors.get(emotion, 1.0 / len(EXPRESSION_LABELS))
                likelihood = probs.get(emotion, 0)

                # Bayesian update
                posterior = prior * likelihood
                corrected_probs[emotion] = posterior
                total += posterior

            # Normalize
            if total > 0:
                corrected_probs = {e: p/total for e, p in corrected_probs.items()}
            else:
                corrected_probs = probs

            # Update prediction
            corrected['probabilities'] = corrected_probs
            corrected['emotion'] = max(corrected_probs, key=corrected_probs.get)
            corrected['confidence'] = corrected_probs[corrected['emotion']]
            corrected['bias_corrected'] = True

        return corrected
