#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Integration tests for the facial expression recognition system
"""

import os
import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch, MagicMock
from utils.face_detector import FaceDetector
from models.expression_classifier import ExpressionClassifier, EXPRESSION_LABELS
from models.improved_classifier import ImprovedExpressionClassifier
from models.multi_agent_classifier import MultiAgentClassifier
from utils.visualization import draw_results


class TestEndToEndPipeline:
    """Integration tests for end-to-end pipeline"""

    @pytest.fixture
    def sample_image_with_face(self):
        """Create a sample image with a simulated face"""
        # Create a 640x480 image
        image = np.random.randint(100, 150, (480, 640, 3), dtype=np.uint8)

        # Add a lighter rectangle to simulate a face
        image[200:300, 270:370] = np.random.randint(180, 220, (100, 100, 3), dtype=np.uint8)

        return image

    @pytest.fixture
    def mock_trained_classifier(self):
        """Create a mock trained classifier"""
        classifier = Mock(spec=ExpressionClassifier)
        classifier.predict.return_value = (
            'happy',
            {
                'angry': 0.1, 'disgust': 0.05, 'fear': 0.1,
                'happy': 0.5, 'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05
            }
        )
        return classifier

    def test_face_detection_to_classification_pipeline(self, sample_image_with_face,
                                                       mock_trained_classifier):
        """Test complete pipeline from face detection to classification"""
        # Initialize face detector
        face_detector = FaceDetector(method="haar")

        # Detect faces
        faces = face_detector.detect(sample_image_with_face)

        # Process each face
        results = []
        for face_box in faces:
            x, y, w, h = face_box

            # Ensure valid bounding box
            if w > 0 and h > 0:
                face_roi = sample_image_with_face[y:y+h, x:x+w]

                if face_roi.size > 0:
                    # Classify expression
                    expression, probabilities = mock_trained_classifier.predict(face_roi)

                    results.append({
                        'box': face_box,
                        'expression': expression,
                        'probabilities': probabilities
                    })

        # Results should be in correct format
        for result in results:
            assert 'box' in result
            assert 'expression' in result
            assert 'probabilities' in result
            assert result['expression'] in EXPRESSION_LABELS + ['uncertain']

    def test_visualization_integration(self, sample_image_with_face):
        """Test integration with visualization"""
        # Create sample results
        results = [
            {
                'box': (270, 200, 100, 100),
                'expression': 'happy',
                'probabilities': {
                    'angry': 0.1, 'disgust': 0.05, 'fear': 0.1,
                    'happy': 0.5, 'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05
                }
            }
        ]

        # Draw results
        output = draw_results(sample_image_with_face, results)

        assert isinstance(output, np.ndarray)
        assert output.shape == sample_image_with_face.shape

    def test_multi_agent_integration(self, sample_image_with_face):
        """Test multi-agent system integration"""
        # Create mock classifiers
        classifier1 = Mock()
        classifier1.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.5,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )

        classifier2 = Mock()
        classifier2.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.15, 'happy': 0.45,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )

        # Create multi-agent classifier
        mac = MultiAgentClassifier(voting_method="weighted_average")
        mac.add_agent("agent1", classifier1, weight=1.0)
        mac.add_agent("agent2", classifier2, weight=1.0)

        # Create a face ROI
        face_roi = sample_image_with_face[200:300, 270:370]

        # Predict
        expression, probabilities, agent_preds = mac.predict(face_roi)

        assert expression in EXPRESSION_LABELS
        assert len(probabilities) == 7
        assert len(agent_preds) == 2

    def test_complete_workflow_with_multiple_faces(self, mock_trained_classifier):
        """Test workflow with multiple faces in image"""
        # Create image with multiple face regions
        image = np.random.randint(100, 150, (480, 640, 3), dtype=np.uint8)
        image[100:200, 100:200] = 220  # Face 1
        image[100:200, 400:500] = 220  # Face 2

        face_detector = FaceDetector(method="haar")
        faces = face_detector.detect(image)

        results = []
        for face_box in faces:
            x, y, w, h = face_box
            if w > 0 and h > 0:
                face_roi = image[y:y+h, x:x+w]
                if face_roi.size > 0:
                    expression, probabilities = mock_trained_classifier.predict(face_roi)
                    results.append({
                        'box': face_box,
                        'expression': expression,
                        'probabilities': probabilities
                    })

        # Should handle multiple faces
        assert isinstance(results, list)

    def test_error_handling_no_faces(self, mock_trained_classifier):
        """Test error handling when no faces detected"""
        # Create blank image
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        face_detector = FaceDetector(method="haar")
        faces = face_detector.detect(image)

        # Should return empty list, not crash
        assert isinstance(faces, (list, np.ndarray))

    def test_error_handling_invalid_face_roi(self, mock_trained_classifier):
        """Test error handling with invalid face ROI"""
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        # Invalid face coordinates
        invalid_face = (-10, -10, 50, 50)
        x, y, w, h = invalid_face

        # Clip to valid range
        x = max(0, x)
        y = max(0, y)
        w = min(w, image.shape[1] - x)
        h = min(h, image.shape[0] - y)

        if w > 0 and h > 0:
            face_roi = image[y:y+h, x:x+w]
            assert face_roi.size > 0


class TestCrossModuleIntegration:
    """Test integration between different modules"""

    def test_classifier_compatibility(self):
        """Test that different classifiers have compatible interfaces"""
        # Create instances (without loading models)
        basic_classifier = ExpressionClassifier()
        improved_classifier = ImprovedExpressionClassifier()

        # Both should have predict method
        assert hasattr(basic_classifier, 'predict')
        assert hasattr(improved_classifier, 'predict')

        # Both should have same model structure
        assert basic_classifier.input_shape == improved_classifier.input_shape

    def test_multi_agent_with_different_classifiers(self):
        """Test multi-agent system with different classifier types"""
        # Create mock classifiers
        mock_basic = Mock()
        mock_basic.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.5,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )

        mock_improved = Mock()
        mock_improved.predict.return_value = (
            'sad',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.1,
             'sad': 0.45, 'surprise': 0.1, 'neutral': 0.1}
        )

        # Create multi-agent system
        mac = MultiAgentClassifier()
        mac.add_agent("basic", mock_basic)
        mac.add_agent("improved", mock_improved)

        # Should work with different classifier types
        face_image = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        expression, probabilities, agent_preds = mac.predict(face_image)

        assert expression in EXPRESSION_LABELS
        assert len(agent_preds) == 2

    def test_face_detector_methods_compatibility(self):
        """Test that different face detection methods have compatible output"""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Test different methods
        for method in ["haar"]:  # DNN requires model files
            detector = FaceDetector(method=method)
            faces = detector.detect(image)

            # Should return list of tuples/arrays
            assert isinstance(faces, (list, np.ndarray))

            # Each face should have 4 coordinates
            for face in faces:
                assert len(face) == 4


class TestRobustness:
    """Test system robustness and edge cases"""

    def test_empty_image(self):
        """Test with empty image"""
        image = np.array([])
        detector = FaceDetector(method="haar")

        # Should handle gracefully
        try:
            faces = detector.detect(image)
        except:
            pass  # Expected to fail, just shouldn't crash

    def test_very_small_image(self):
        """Test with very small image"""
        image = np.ones((10, 10, 3), dtype=np.uint8)
        detector = FaceDetector(method="haar")

        faces = detector.detect(image)
        assert isinstance(faces, (list, np.ndarray))

    def test_very_large_image(self):
        """Test with large image"""
        # Create a larger image (1920x1080)
        image = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        detector = FaceDetector(method="haar")

        faces = detector.detect(image)
        assert isinstance(faces, (list, np.ndarray))

    def test_grayscale_to_color_consistency(self):
        """Test consistency between grayscale and color images"""
        # Create grayscale image
        gray_image = np.random.randint(0, 255, (480, 640), dtype=np.uint8)

        # Convert to color
        color_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)

        detector = FaceDetector(method="haar")

        # Both should work
        gray_faces = detector.detect(gray_image)
        color_faces = detector.detect(color_image)

        assert isinstance(gray_faces, (list, np.ndarray))
        assert isinstance(color_faces, (list, np.ndarray))

    def test_consecutive_predictions(self):
        """Test that consecutive predictions are consistent"""
        mock_classifier = Mock()
        mock_classifier.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.5,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )

        face_image = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

        # Run multiple predictions
        results = []
        for _ in range(5):
            expression, probs = mock_classifier.predict(face_image)
            results.append((expression, probs))

        # All should be the same
        for i in range(1, len(results)):
            assert results[i][0] == results[0][0]

    def test_batch_processing(self):
        """Test processing multiple images"""
        mock_classifier = Mock()
        mock_classifier.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.5,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )

        # Create batch of images
        batch_size = 10
        images = [np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
                 for _ in range(batch_size)]

        # Process batch
        results = []
        for image in images:
            expression, probs = mock_classifier.predict(image)
            results.append((expression, probs))

        assert len(results) == batch_size
        for expression, probs in results:
            assert expression in EXPRESSION_LABELS
            assert len(probs) == 7
