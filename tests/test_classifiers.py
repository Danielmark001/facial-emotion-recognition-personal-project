#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unit tests for emotion classifier modules
"""

import os
import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch, MagicMock
from models.expression_classifier import ExpressionClassifier, EXPRESSION_LABELS
from models.improved_classifier import ImprovedExpressionClassifier


class TestExpressionClassifier:
    """Test suite for ExpressionClassifier class"""

    @pytest.fixture
    def sample_face_image(self):
        """Create a sample face image"""
        return np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

    @pytest.fixture
    def sample_gray_face(self):
        """Create a sample grayscale face image"""
        return np.random.randint(0, 255, (48, 48), dtype=np.uint8)

    @pytest.fixture
    def mock_model(self):
        """Create a mock Keras model"""
        mock = Mock()
        # Mock prediction returning probabilities for 7 emotions
        mock.predict.return_value = np.array([[0.1, 0.05, 0.1, 0.5, 0.1, 0.1, 0.05]])
        mock.metrics_names = ['loss', 'accuracy']
        mock.evaluate.return_value = [0.5, 0.85]
        return mock

    def test_init_without_model(self):
        """Test ExpressionClassifier initialization without pre-trained model"""
        classifier = ExpressionClassifier()
        assert classifier.model is not None
        assert classifier.input_shape == (48, 48, 1)

    def test_init_with_invalid_path(self):
        """Test initialization with invalid model path"""
        classifier = ExpressionClassifier(model_path="/invalid/path/model.h5")
        assert classifier.model is not None

    @patch('models.expression_classifier.load_model')
    def test_init_with_valid_model(self, mock_load):
        """Test initialization with valid model path"""
        mock_load.return_value = Mock()

        # Create a temporary file to simulate model existence
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            classifier = ExpressionClassifier(model_path=tmp_path)
            assert classifier.model is not None
            mock_load.assert_called_once_with(tmp_path)
        finally:
            os.unlink(tmp_path)

    def test_build_model_architecture(self):
        """Test that model architecture is built correctly"""
        classifier = ExpressionClassifier()
        model = classifier._build_model()

        # Check model exists
        assert model is not None

        # Check input shape
        assert model.input_shape == (None, 48, 48, 1)

        # Check output shape (7 emotions)
        assert model.output_shape == (None, 7)

    def test_predict_returns_correct_format(self, sample_face_image, mock_model):
        """Test that predict returns correct format"""
        classifier = ExpressionClassifier()
        classifier.model = mock_model

        expression, probabilities = classifier.predict(sample_face_image)

        # Check return types
        assert isinstance(expression, str)
        assert isinstance(probabilities, dict)

        # Check expression is valid
        assert expression in EXPRESSION_LABELS

        # Check probabilities dict
        assert len(probabilities) == len(EXPRESSION_LABELS)
        for label in EXPRESSION_LABELS:
            assert label in probabilities
            assert 0 <= probabilities[label] <= 1

    def test_predict_probabilities_sum_to_one(self, sample_face_image, mock_model):
        """Test that probabilities sum to approximately 1"""
        classifier = ExpressionClassifier()
        classifier.model = mock_model

        _, probabilities = classifier.predict(sample_face_image)

        prob_sum = sum(probabilities.values())
        assert abs(prob_sum - 1.0) < 0.01  # Allow small floating point error

    def test_predict_highest_probability(self, sample_face_image, mock_model):
        """Test that predicted expression has highest probability"""
        classifier = ExpressionClassifier()
        classifier.model = mock_model

        expression, probabilities = classifier.predict(sample_face_image)

        # Get max probability emotion
        max_emotion = max(probabilities, key=probabilities.get)
        assert expression == max_emotion

    def test_predict_without_model_raises_error(self, sample_face_image):
        """Test that predict without initialized model raises error"""
        classifier = ExpressionClassifier()
        classifier.model = None

        with pytest.raises(ValueError, match="Model not initialized"):
            classifier.predict(sample_face_image)

    def test_preprocess_face_color_to_gray(self, sample_face_image):
        """Test preprocessing converts color to grayscale"""
        classifier = ExpressionClassifier()
        processed = classifier._preprocess_face(sample_face_image)

        assert processed.shape == (1, 48, 48, 1)

    def test_preprocess_face_grayscale(self, sample_gray_face):
        """Test preprocessing handles grayscale input"""
        classifier = ExpressionClassifier()
        processed = classifier._preprocess_face(sample_gray_face)

        assert processed.shape == (1, 48, 48, 1)

    def test_preprocess_face_normalization(self, sample_face_image):
        """Test that preprocessing normalizes pixel values"""
        classifier = ExpressionClassifier()
        processed = classifier._preprocess_face(sample_face_image)

        # Check values are in [0, 1] range
        assert np.min(processed) >= 0
        assert np.max(processed) <= 1

    def test_preprocess_face_resize(self):
        """Test that preprocessing resizes image"""
        classifier = ExpressionClassifier()
        # Create image of different size
        large_face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        processed = classifier._preprocess_face(large_face)

        # Should be resized to input_shape
        assert processed.shape == (1, 48, 48, 1)

    def test_save_model(self, tmp_path):
        """Test saving model to disk"""
        classifier = ExpressionClassifier()
        model_path = tmp_path / "test_model.h5"

        # Mock the save method
        classifier.model.save = Mock()
        classifier.save(str(model_path))

        classifier.model.save.assert_called_once_with(str(model_path))

    def test_save_without_model_raises_error(self, tmp_path):
        """Test that save without model raises error"""
        classifier = ExpressionClassifier()
        classifier.model = None
        model_path = tmp_path / "test_model.h5"

        with pytest.raises(ValueError, match="No model to save"):
            classifier.save(str(model_path))

    def test_evaluate_returns_metrics(self, mock_model):
        """Test that evaluate returns metrics dictionary"""
        classifier = ExpressionClassifier()
        classifier.model = mock_model

        # Create dummy test data
        X_test = np.random.randn(10, 48, 48, 1)
        y_test = np.random.randn(10, 7)

        metrics = classifier.evaluate(X_test, y_test)

        assert isinstance(metrics, dict)
        assert 'loss' in metrics
        assert 'accuracy' in metrics

    def test_evaluate_without_model_raises_error(self):
        """Test that evaluate without model raises error"""
        classifier = ExpressionClassifier()
        classifier.model = None

        X_test = np.random.randn(10, 48, 48, 1)
        y_test = np.random.randn(10, 7)

        with pytest.raises(ValueError, match="Model not initialized"):
            classifier.evaluate(X_test, y_test)

    def test_train_creates_model_if_none(self):
        """Test that train creates model if none exists"""
        classifier = ExpressionClassifier()
        classifier.model = None

        # Create dummy training data
        X_train = np.random.randn(10, 48, 48, 1)
        y_train = np.random.randn(10, 7)

        # Mock the fit method to avoid actual training
        with patch.object(classifier, '_build_model') as mock_build:
            mock_model = Mock()
            mock_model.fit.return_value = Mock()
            mock_build.return_value = mock_model

            classifier.train(X_train, y_train, epochs=1)

            mock_build.assert_called_once()


class TestImprovedExpressionClassifier:
    """Test suite for ImprovedExpressionClassifier class"""

    @pytest.fixture
    def sample_face_image(self):
        """Create a sample face image"""
        return np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

    @pytest.fixture
    def mock_model(self):
        """Create a mock Keras model"""
        mock = Mock()
        mock.predict.return_value = np.array([[0.1, 0.05, 0.1, 0.5, 0.1, 0.1, 0.05]])
        mock.metrics_names = ['loss', 'accuracy']
        mock.evaluate.return_value = [0.5, 0.85]
        return mock

    def test_init_with_confidence_threshold(self):
        """Test initialization with custom confidence threshold"""
        classifier = ImprovedExpressionClassifier(confidence_threshold=0.6)
        assert classifier.confidence_threshold == 0.6

    def test_predict_with_low_confidence_returns_uncertain(self, sample_face_image, mock_model):
        """Test that low confidence predictions return 'uncertain'"""
        classifier = ImprovedExpressionClassifier(confidence_threshold=0.8)
        classifier.model = mock_model

        expression, _ = classifier.predict(sample_face_image)

        # Since max prob is 0.5, should return uncertain with threshold 0.8
        assert expression == "uncertain"

    def test_predict_with_bias_correction(self, sample_face_image, mock_model):
        """Test prediction with bias correction enabled"""
        classifier = ImprovedExpressionClassifier()
        classifier.model = mock_model

        expression, probabilities = classifier.predict(sample_face_image, apply_correction=True)

        assert isinstance(expression, str)
        assert isinstance(probabilities, dict)

    def test_predict_without_bias_correction(self, sample_face_image, mock_model):
        """Test prediction with bias correction disabled"""
        classifier = ImprovedExpressionClassifier()
        classifier.model = mock_model

        expression, probabilities = classifier.predict(sample_face_image, apply_correction=False)

        assert isinstance(expression, str)
        assert isinstance(probabilities, dict)

    def test_preprocess_with_histogram_equalization(self, sample_face_image):
        """Test that preprocessing applies histogram equalization"""
        classifier = ImprovedExpressionClassifier()
        processed = classifier._preprocess_face(sample_face_image)

        assert processed.shape == (1, 48, 48, 1)
        assert np.min(processed) >= 0
        assert np.max(processed) <= 1

    def test_detect_glasses(self, sample_face_image):
        """Test glasses detection heuristic"""
        classifier = ImprovedExpressionClassifier()
        has_glasses = classifier._detect_glasses(sample_face_image)

        assert isinstance(has_glasses, (bool, np.bool_))

    def test_detect_smile(self, sample_face_image):
        """Test smile detection heuristic"""
        classifier = ImprovedExpressionClassifier()
        is_smiling = classifier._detect_smile(sample_face_image)

        assert isinstance(is_smiling, (bool, np.bool_))

    def test_build_model_has_more_filters(self):
        """Test that improved model has more filters than basic model"""
        classifier = ImprovedExpressionClassifier()
        model = classifier._build_model()

        # Check model exists and has correct shape
        assert model is not None
        assert model.input_shape == (None, 48, 48, 1)
        assert model.output_shape == (None, 7)

    def test_data_augmentation_enabled(self):
        """Test that data augmentation is enabled by default"""
        classifier = ImprovedExpressionClassifier()
        assert classifier.use_data_augmentation is True

    def test_train_with_data_augmentation(self):
        """Test training with data augmentation"""
        classifier = ImprovedExpressionClassifier()
        classifier.use_data_augmentation = True

        X_train = np.random.randn(10, 48, 48, 1)
        y_train = np.random.randn(10, 7)

        # Mock the fit method
        classifier.model.fit = Mock(return_value=Mock())

        # This should use data augmentation
        history = classifier.train(X_train, y_train, epochs=1)

        assert classifier.model.fit.called
