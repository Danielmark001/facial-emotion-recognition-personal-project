#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Classification Agent implementations for emotion recognition.

This module provides specialized agents for emotion classification using:
- Single CNN models
- Ensemble voting across multiple models
"""

import os
import cv2
import numpy as np
from typing import Dict, Any, List, Tuple
from collections import Counter
from .base_agent import BaseAgent, AgentType


# Emotion labels
EXPRESSION_LABELS = [
    'angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'
]


class ClassificationAgent(BaseAgent):
    """
    Base class for emotion classification agents.

    Handles loading models and predicting emotions from face images.
    """

    def __init__(self, agent_id: str, config: Dict = None):
        """
        Initialize classification agent.

        Args:
            agent_id: Unique identifier for this agent
            config: Configuration dictionary with model_path
        """
        super().__init__(agent_id, AgentType.CLASSIFICATION, config)

        self.model = None
        self.input_shape = tuple(self.config.get('input_shape', (48, 48, 1)))

        # Load model if path provided
        model_path = self.config.get('model_path')
        if model_path and os.path.isfile(model_path):
            self._load_model(model_path)

    def _load_model(self, model_path: str):
        """
        Load a pre-trained model.

        Args:
            model_path: Path to the model file
        """
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            self.logger.info(f"Loaded model from {model_path}")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            self.model = None

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process face image to predict emotion.

        Args:
            data: Dictionary containing 'face_image' or 'faces' key

        Returns:
            Dictionary with predictions
        """
        if self.model is None:
            return {'error': 'Model not loaded', 'predictions': []}

        try:
            # Handle single face or multiple faces
            if 'face_image' in data:
                predictions = [self._predict_single(data['face_image'])]
            elif 'faces' in data:
                predictions = [self._predict_single(face) for face in data['faces']]
            else:
                return {'error': 'No face images provided', 'predictions': []}

            # Update state
            self.state['last_action'] = 'emotion_classification'
            self.state['predictions_made'] = len(predictions)

            return {
                'predictions': predictions,
                'count': len(predictions),
                'agent_id': self.agent_id,
                'success': True
            }

        except Exception as e:
            self.logger.error(f"Classification failed: {e}")
            self.state['error_count'] += 1
            return {
                'error': str(e),
                'predictions': [],
                'success': False
            }

    def _predict_single(self, face_image: np.ndarray) -> Dict[str, Any]:
        """
        Predict emotion for a single face image.

        Args:
            face_image: Face image array

        Returns:
            Dictionary with emotion and probabilities
        """
        # Preprocess the face
        processed_face = self._preprocess_face(face_image)

        # Make prediction
        prediction = self.model.predict(processed_face, verbose=0)[0]

        # Get emotion and probabilities
        emotion_idx = np.argmax(prediction)
        emotion = EXPRESSION_LABELS[emotion_idx]
        confidence = float(prediction[emotion_idx])

        probabilities = {
            label: float(prob)
            for label, prob in zip(EXPRESSION_LABELS, prediction)
        }

        return {
            'emotion': emotion,
            'confidence': confidence,
            'probabilities': probabilities
        }

    def _preprocess_face(self, face_image: np.ndarray) -> np.ndarray:
        """
        Preprocess face image for model input.

        Args:
            face_image: Input face image

        Returns:
            Preprocessed image ready for model
        """
        # Convert to grayscale if needed
        if len(face_image.shape) == 3 and face_image.shape[2] > 1:
            gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray_face = face_image

        # Resize to model input size
        resized_face = cv2.resize(gray_face, (self.input_shape[0], self.input_shape[1]))

        # Normalize to [0, 1]
        normalized_face = resized_face / 255.0

        # Reshape for model input
        input_face = normalized_face.reshape(1, self.input_shape[0],
                                             self.input_shape[1], self.input_shape[2])

        return input_face


class EnsembleClassificationAgent(BaseAgent):
    """
    Ensemble classification agent that combines predictions from multiple models.

    Uses voting and weighted averaging to improve accuracy.
    """

    def __init__(self, agent_id: str = "ensemble_classifier", config: Dict = None):
        """
        Initialize ensemble classification agent.

        Args:
            agent_id: Unique identifier
            config: Configuration with model_paths list
        """
        super().__init__(agent_id, AgentType.CLASSIFICATION, config)

        self.classifiers = []
        self.input_shape = tuple(self.config.get('input_shape', (48, 48, 1)))
        self.voting_method = self.config.get('voting_method', 'soft')  # 'hard' or 'soft'

        # Load multiple models
        model_paths = self.config.get('model_paths', [])
        if not model_paths:
            # Try to load a single model if provided
            single_model = self.config.get('model_path')
            if single_model:
                model_paths = [single_model]

        for i, model_path in enumerate(model_paths):
            if os.path.isfile(model_path):
                classifier_config = {
                    'model_path': model_path,
                    'input_shape': self.input_shape
                }
                classifier = ClassificationAgent(
                    agent_id=f"{agent_id}_model_{i}",
                    config=classifier_config
                )
                self.classifiers.append(classifier)
                self.logger.info(f"Loaded ensemble model {i+1}/{len(model_paths)}")

        if not self.classifiers:
            self.logger.warning("No models loaded for ensemble")

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process faces using ensemble of classifiers.

        Args:
            data: Dictionary containing face images

        Returns:
            Dictionary with ensemble predictions
        """
        if not self.classifiers:
            return {'error': 'No classifiers available', 'predictions': []}

        try:
            # Get predictions from all classifiers
            all_predictions = []
            for classifier in self.classifiers:
                result = classifier.process(data)
                if result.get('success'):
                    all_predictions.append(result['predictions'])

            if not all_predictions:
                return {'error': 'All classifiers failed', 'predictions': []}

            # Combine predictions
            if self.voting_method == 'hard':
                final_predictions = self._hard_voting(all_predictions)
            else:
                final_predictions = self._soft_voting(all_predictions)

            # Update state
            self.state['last_action'] = 'ensemble_classification'
            self.state['predictions_made'] = len(final_predictions)
            self.state['num_classifiers'] = len(self.classifiers)

            return {
                'predictions': final_predictions,
                'count': len(final_predictions),
                'ensemble_size': len(self.classifiers),
                'voting_method': self.voting_method,
                'agent_id': self.agent_id,
                'success': True
            }

        except Exception as e:
            self.logger.error(f"Ensemble classification failed: {e}")
            self.state['error_count'] += 1
            return {
                'error': str(e),
                'predictions': [],
                'success': False
            }

    def _hard_voting(self, all_predictions: List[List[Dict]]) -> List[Dict]:
        """
        Hard voting: majority vote on emotion labels.

        Args:
            all_predictions: List of prediction lists from each classifier

        Returns:
            Final predictions based on majority vote
        """
        # Transpose: group predictions for each face
        num_faces = len(all_predictions[0])
        final_predictions = []

        for i in range(num_faces):
            # Get all emotions predicted for this face
            emotions = [preds[i]['emotion'] for preds in all_predictions]

            # Count votes
            vote_counts = Counter(emotions)
            winning_emotion = vote_counts.most_common(1)[0][0]

            # Calculate average probabilities for the winning emotion
            winning_probs = []
            all_probs = {}

            for preds in all_predictions:
                pred = preds[i]
                winning_probs.append(pred['probabilities'][winning_emotion])

                # Collect all probabilities
                for emotion, prob in pred['probabilities'].items():
                    if emotion not in all_probs:
                        all_probs[emotion] = []
                    all_probs[emotion].append(prob)

            # Average probabilities
            avg_probs = {
                emotion: np.mean(probs)
                for emotion, probs in all_probs.items()
            }

            final_predictions.append({
                'emotion': winning_emotion,
                'confidence': float(np.mean(winning_probs)),
                'probabilities': avg_probs,
                'votes': dict(vote_counts)
            })

        return final_predictions

    def _soft_voting(self, all_predictions: List[List[Dict]]) -> List[Dict]:
        """
        Soft voting: average probabilities across all models.

        Args:
            all_predictions: List of prediction lists from each classifier

        Returns:
            Final predictions based on averaged probabilities
        """
        num_faces = len(all_predictions[0])
        final_predictions = []

        for i in range(num_faces):
            # Collect probabilities from all classifiers
            all_probs = {emotion: [] for emotion in EXPRESSION_LABELS}

            for preds in all_predictions:
                pred = preds[i]
                for emotion, prob in pred['probabilities'].items():
                    all_probs[emotion].append(prob)

            # Average probabilities
            avg_probs = {
                emotion: float(np.mean(probs))
                for emotion, probs in all_probs.items()
            }

            # Get emotion with highest average probability
            winning_emotion = max(avg_probs, key=avg_probs.get)
            confidence = avg_probs[winning_emotion]

            final_predictions.append({
                'emotion': winning_emotion,
                'confidence': confidence,
                'probabilities': avg_probs
            })

        return final_predictions
