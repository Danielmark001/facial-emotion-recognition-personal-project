#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ensemble classifier for facial expression recognition.
Combines multiple models using weighted voting based on confidence scores.
"""

import os
import cv2
import numpy as np
import pickle
from typing import List, Dict, Tuple

# Import individual classifiers
from models.expression_classifier import ExpressionClassifier
from models.improved_classifier import ImprovedExpressionClassifier
from models.attention_classifier import AttentionClassifier
from models.resnet_classifier import ResNetClassifier


EXPRESSION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']


class EnsembleClassifier:
    """
    Ensemble classifier that combines multiple models for improved accuracy.
    Uses weighted voting based on model confidence and performance.
    """

    def __init__(self, models=None, weights=None, voting='soft',
                 confidence_threshold=0.5):
        """
        Initialize the ensemble classifier.

        Args:
            models: List of model instances (classifiers)
            weights: List of weights for each model (None for equal weights)
            voting: Voting strategy ('soft' for weighted average, 'hard' for majority vote)
            confidence_threshold: Minimum confidence threshold for predictions
        """
        self.models = models or []
        self.voting = voting
        self.confidence_threshold = confidence_threshold

        # Initialize weights
        if weights is None:
            self.weights = np.ones(len(self.models)) / len(self.models) if self.models else []
        else:
            # Normalize weights
            weights = np.array(weights)
            self.weights = weights / np.sum(weights)

        # Model performance history for adaptive weighting
        self.performance_history = {i: [] for i in range(len(self.models))}

    def add_model(self, model, weight=1.0):
        """
        Add a model to the ensemble.

        Args:
            model: Model instance to add
            weight: Weight for this model
        """
        self.models.append(model)

        # Update weights
        current_weights = list(self.weights) + [weight]
        self.weights = np.array(current_weights) / np.sum(current_weights)

        # Add performance history
        self.performance_history[len(self.models) - 1] = []

    def remove_model(self, index):
        """
        Remove a model from the ensemble.

        Args:
            index: Index of the model to remove
        """
        if 0 <= index < len(self.models):
            self.models.pop(index)
            self.weights = np.delete(self.weights, index)

            # Renormalize weights
            if len(self.weights) > 0:
                self.weights = self.weights / np.sum(self.weights)

            # Remove performance history
            del self.performance_history[index]

    def predict(self, face_image, return_all_predictions=False):
        """
        Predict expression using ensemble of models.

        Args:
            face_image: Input face image
            return_all_predictions: Whether to return predictions from all models

        Returns:
            If return_all_predictions is False:
                Tuple of (expression_label, probabilities_dict)
            If return_all_predictions is True:
                Tuple of (expression_label, probabilities_dict, all_predictions)
        """
        if not self.models:
            raise ValueError("No models in ensemble. Add at least one model.")

        # Get predictions from all models
        all_predictions = []
        all_probabilities = []

        for model in self.models:
            _, probs = model.predict(face_image)
            # Convert probabilities dict to array
            prob_array = np.array([probs[label] for label in EXPRESSION_LABELS])
            all_probabilities.append(prob_array)
            all_predictions.append(probs)

        all_probabilities = np.array(all_probabilities)

        # Combine predictions based on voting strategy
        if self.voting == 'soft':
            # Weighted average of probabilities
            ensemble_probs = np.average(all_probabilities, axis=0, weights=self.weights)
        elif self.voting == 'hard':
            # Majority voting
            predictions = [np.argmax(probs) for probs in all_probabilities]
            ensemble_pred = np.bincount(predictions, weights=self.weights).argmax()
            ensemble_probs = np.zeros(len(EXPRESSION_LABELS))
            ensemble_probs[ensemble_pred] = 1.0
        elif self.voting == 'confidence_weighted':
            # Weight by confidence scores
            confidence_weights = np.max(all_probabilities, axis=1)
            confidence_weights = confidence_weights * self.weights
            confidence_weights = confidence_weights / np.sum(confidence_weights)
            ensemble_probs = np.average(all_probabilities, axis=0, weights=confidence_weights)
        else:
            raise ValueError(f"Unknown voting strategy: {self.voting}")

        # Get the most likely expression
        expression_idx = np.argmax(ensemble_probs)
        expression = EXPRESSION_LABELS[expression_idx]

        # Apply confidence threshold
        if ensemble_probs[expression_idx] < self.confidence_threshold:
            expression = "uncertain"

        # Create probabilities dictionary
        probabilities = {label: float(prob) for label, prob in zip(EXPRESSION_LABELS, ensemble_probs)}

        if return_all_predictions:
            return expression, probabilities, all_predictions
        else:
            return expression, probabilities

    def predict_batch(self, face_images):
        """
        Predict expressions for a batch of face images.

        Args:
            face_images: Batch of preprocessed face images (N, H, W, C)

        Returns:
            Array of ensemble prediction probabilities (N, num_classes)
        """
        if not self.models:
            raise ValueError("No models in ensemble.")

        # Get predictions from all models
        all_batch_predictions = []

        for model in self.models:
            batch_probs = model.predict_batch(face_images)
            all_batch_predictions.append(batch_probs)

        all_batch_predictions = np.array(all_batch_predictions)  # (num_models, N, num_classes)

        # Combine predictions
        if self.voting == 'soft':
            # Weighted average
            ensemble_probs = np.average(all_batch_predictions, axis=0, weights=self.weights)
        elif self.voting == 'hard':
            # Majority voting
            predictions = np.argmax(all_batch_predictions, axis=2)  # (num_models, N)
            ensemble_probs = np.zeros((face_images.shape[0], len(EXPRESSION_LABELS)))
            for i in range(face_images.shape[0]):
                pred = np.bincount(predictions[:, i], weights=self.weights).argmax()
                ensemble_probs[i, pred] = 1.0
        elif self.voting == 'confidence_weighted':
            # Weight by confidence
            confidence_weights = np.max(all_batch_predictions, axis=2)  # (num_models, N)
            confidence_weights = confidence_weights * self.weights[:, np.newaxis]
            confidence_weights = confidence_weights / np.sum(confidence_weights, axis=0, keepdims=True)
            ensemble_probs = np.sum(
                all_batch_predictions * confidence_weights[:, :, np.newaxis],
                axis=0
            )
        else:
            raise ValueError(f"Unknown voting strategy: {self.voting}")

        return ensemble_probs

    def update_weights_from_performance(self, X_val, y_val):
        """
        Update model weights based on validation performance.

        Args:
            X_val: Validation features
            y_val: Validation labels (one-hot encoded)
        """
        if not self.models:
            return

        # Evaluate each model
        accuracies = []
        for i, model in enumerate(self.models):
            predictions = model.predict_batch(X_val)
            pred_labels = np.argmax(predictions, axis=1)
            true_labels = np.argmax(y_val, axis=1)
            accuracy = np.mean(pred_labels == true_labels)
            accuracies.append(accuracy)

            # Update performance history
            self.performance_history[i].append(accuracy)

        # Update weights based on performance
        accuracies = np.array(accuracies)

        # Option 1: Direct proportion to accuracy
        # self.weights = accuracies / np.sum(accuracies)

        # Option 2: Exponential weighting (emphasizes better models)
        exp_accuracies = np.exp(accuracies * 5)  # Scale factor of 5
        self.weights = exp_accuracies / np.sum(exp_accuracies)

        print("Updated ensemble weights based on validation performance:")
        for i, (acc, weight) in enumerate(zip(accuracies, self.weights)):
            print(f"  Model {i}: Accuracy={acc:.4f}, Weight={weight:.4f}")

    def cross_validate_weights(self, X_train, y_train, n_folds=5):
        """
        Use cross-validation to find optimal weights.

        Args:
            X_train: Training features
            y_train: Training labels
            n_folds: Number of cross-validation folds

        Returns:
            Optimized weights
        """
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        fold_weights = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
            print(f"\nCross-validation fold {fold + 1}/{n_folds}")

            X_val_fold = X_train[val_idx]
            y_val_fold = y_train[val_idx]

            # Update weights based on this fold
            self.update_weights_from_performance(X_val_fold, y_val_fold)
            fold_weights.append(self.weights.copy())

        # Average weights across folds
        self.weights = np.mean(fold_weights, axis=0)
        self.weights = self.weights / np.sum(self.weights)

        print("\nFinal cross-validated weights:")
        for i, weight in enumerate(self.weights):
            print(f"  Model {i}: Weight={weight:.4f}")

        return self.weights

    def evaluate(self, X_test, y_test):
        """
        Evaluate the ensemble on test data.

        Args:
            X_test: Test features
            y_test: Test labels (one-hot encoded)

        Returns:
            Dictionary of evaluation metrics
        """
        if not self.models:
            raise ValueError("No models in ensemble.")

        # Get ensemble predictions
        ensemble_probs = self.predict_batch(X_test)
        ensemble_preds = np.argmax(ensemble_probs, axis=1)
        true_labels = np.argmax(y_test, axis=1)

        # Calculate metrics
        accuracy = np.mean(ensemble_preds == true_labels)

        # Per-class accuracy
        per_class_acc = []
        for i in range(len(EXPRESSION_LABELS)):
            mask = true_labels == i
            if np.sum(mask) > 0:
                class_acc = np.mean(ensemble_preds[mask] == true_labels[mask])
                per_class_acc.append(class_acc)
            else:
                per_class_acc.append(0.0)

        metrics = {
            'accuracy': accuracy,
            'per_class_accuracy': per_class_acc,
            'ensemble_weights': self.weights.tolist()
        }

        return metrics

    def save(self, save_dir):
        """
        Save the ensemble configuration.

        Args:
            save_dir: Directory to save ensemble configuration
        """
        os.makedirs(save_dir, exist_ok=True)

        # Save ensemble configuration
        config = {
            'num_models': len(self.models),
            'weights': self.weights.tolist(),
            'voting': self.voting,
            'confidence_threshold': self.confidence_threshold,
            'performance_history': self.performance_history
        }

        config_path = os.path.join(save_dir, 'ensemble_config.pkl')
        with open(config_path, 'wb') as f:
            pickle.dump(config, f)

        print(f"Ensemble configuration saved to {config_path}")

        # Save individual models
        for i, model in enumerate(self.models):
            model_path = os.path.join(save_dir, f'model_{i}.h5')
            model.save(model_path)
            print(f"Model {i} saved to {model_path}")

    @classmethod
    def load(cls, save_dir, model_classes):
        """
        Load ensemble from saved configuration.

        Args:
            save_dir: Directory containing saved ensemble
            model_classes: List of model class types in the same order as saved

        Returns:
            Loaded EnsembleClassifier instance
        """
        # Load configuration
        config_path = os.path.join(save_dir, 'ensemble_config.pkl')
        with open(config_path, 'rb') as f:
            config = pickle.load(f)

        # Load models
        models = []
        for i in range(config['num_models']):
            model_path = os.path.join(save_dir, f'model_{i}.h5')
            if i < len(model_classes):
                model = model_classes[i](model_path=model_path)
                models.append(model)

        # Create ensemble
        ensemble = cls(
            models=models,
            weights=config['weights'],
            voting=config['voting'],
            confidence_threshold=config['confidence_threshold']
        )
        ensemble.performance_history = config['performance_history']

        print(f"Loaded ensemble with {len(models)} models from {save_dir}")

        return ensemble

    def get_model_agreement(self, face_image):
        """
        Calculate agreement between models for a given prediction.

        Args:
            face_image: Input face image

        Returns:
            Dictionary with agreement metrics
        """
        if not self.models:
            raise ValueError("No models in ensemble.")

        # Get predictions from all models
        all_predictions = []
        for model in self.models:
            _, probs = model.predict(face_image)
            pred_label = max(probs, key=probs.get)
            all_predictions.append(pred_label)

        # Calculate agreement
        from collections import Counter
        prediction_counts = Counter(all_predictions)
        most_common = prediction_counts.most_common(1)[0]

        agreement = {
            'predictions': all_predictions,
            'consensus': most_common[0],
            'agreement_rate': most_common[1] / len(self.models),
            'distribution': dict(prediction_counts)
        }

        return agreement

    def __len__(self):
        """Return the number of models in the ensemble."""
        return len(self.models)

    def __repr__(self):
        """String representation of the ensemble."""
        return (f"EnsembleClassifier(n_models={len(self.models)}, "
                f"voting={self.voting}, "
                f"weights={self.weights.tolist()})")


def create_default_ensemble(input_shape=(48, 48, 1)):
    """
    Create a default ensemble with multiple model architectures.

    Args:
        input_shape: Input shape for the models

    Returns:
        EnsembleClassifier instance with multiple models
    """
    # Create models with different architectures
    models = [
        ExpressionClassifier(input_shape=input_shape),
        ImprovedExpressionClassifier(input_shape=input_shape),
        AttentionClassifier(input_shape=input_shape),
        ResNetClassifier(input_shape=input_shape, use_pretrained=None)
    ]

    # Create ensemble with equal weights initially
    ensemble = EnsembleClassifier(
        models=models,
        voting='confidence_weighted'
    )

    return ensemble
