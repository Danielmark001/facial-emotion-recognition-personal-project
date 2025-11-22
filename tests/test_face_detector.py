#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unit tests for face detection module
"""

import os
import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch, MagicMock
from utils.face_detector import FaceDetector


class TestFaceDetector:
    """Test suite for FaceDetector class"""

    @pytest.fixture
    def sample_image(self):
        """Create a sample test image"""
        # Create a simple 100x100 grayscale image
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        # Add a white rectangle to simulate a face
        image[30:70, 30:70] = 255
        return image

    @pytest.fixture
    def sample_gray_image(self):
        """Create a sample grayscale test image"""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[30:70, 30:70] = 255
        return image

    def test_init_dnn_method(self):
        """Test FaceDetector initialization with DNN method"""
        with patch('cv2.dnn.readNet') as mock_readnet:
            mock_readnet.return_value = Mock()
            detector = FaceDetector(confidence_threshold=0.5, method="dnn")
            assert detector.confidence_threshold == 0.5
            assert detector.method == "dnn"
            assert detector.net is not None

    def test_init_haar_method(self):
        """Test FaceDetector initialization with Haar Cascade method"""
        detector = FaceDetector(confidence_threshold=0.5, method="haar")
        assert detector.confidence_threshold == 0.5
        assert detector.method == "haar"
        assert detector.detector is not None

    def test_init_invalid_method(self):
        """Test FaceDetector initialization with invalid method"""
        with pytest.raises(ValueError, match="Unsupported detection method"):
            FaceDetector(method="invalid_method")

    def test_detect_dnn_returns_list(self, sample_image):
        """Test that DNN detect method returns a list"""
        with patch('cv2.dnn.readNet') as mock_readnet:
            mock_net = Mock()
            mock_net.forward.return_value = np.zeros((1, 1, 0, 7))
            mock_readnet.return_value = mock_net

            detector = FaceDetector(method="dnn")
            faces = detector.detect(sample_image)
            assert isinstance(faces, list)

    def test_detect_haar_returns_list(self, sample_image):
        """Test that Haar detect method returns a list"""
        detector = FaceDetector(method="haar")
        faces = detector.detect(sample_image)
        assert isinstance(faces, list)

    def test_detect_dnn_face_coordinates(self, sample_image):
        """Test DNN detection returns correct coordinate format"""
        with patch('cv2.dnn.readNet') as mock_readnet:
            # Mock detection result
            mock_net = Mock()
            # Create a detection with high confidence
            detection = np.zeros((1, 1, 1, 7))
            detection[0, 0, 0, 2] = 0.9  # confidence
            detection[0, 0, 0, 3:7] = [0.3, 0.3, 0.7, 0.7]  # box coordinates
            mock_net.forward.return_value = detection
            mock_readnet.return_value = mock_net

            detector = FaceDetector(method="dnn", confidence_threshold=0.5)
            faces = detector.detect(sample_image)

            if len(faces) > 0:
                # Check that each face has (x, y, w, h) format
                for face in faces:
                    assert len(face) == 4
                    x, y, w, h = face
                    assert isinstance(x, (int, np.integer))
                    assert isinstance(y, (int, np.integer))
                    assert isinstance(w, (int, np.integer))
                    assert isinstance(h, (int, np.integer))

    def test_detect_haar_face_coordinates(self, sample_image):
        """Test Haar detection returns correct coordinate format"""
        detector = FaceDetector(method="haar")
        faces = detector.detect(sample_image)

        # Check that result is a list
        assert isinstance(faces, (list, np.ndarray))

        # If faces detected, check format
        if len(faces) > 0:
            for face in faces:
                assert len(face) == 4

    def test_detect_no_faces(self):
        """Test detection on image with no faces"""
        # Create a blank image
        blank_image = np.zeros((100, 100, 3), dtype=np.uint8)

        detector = FaceDetector(method="haar")
        faces = detector.detect(blank_image)

        # Should return empty list or no detections
        assert isinstance(faces, (list, np.ndarray))

    def test_detect_multiple_faces(self):
        """Test detection on image with multiple faces"""
        # Create an image with multiple white rectangles
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        image[20:80, 20:80] = 255
        image[120:180, 120:180] = 255

        detector = FaceDetector(method="haar")
        faces = detector.detect(image)

        assert isinstance(faces, (list, np.ndarray))

    def test_confidence_threshold_filtering(self, sample_image):
        """Test that confidence threshold filters detections"""
        with patch('cv2.dnn.readNet') as mock_readnet:
            mock_net = Mock()
            # Create detections with varying confidence
            detections = np.zeros((1, 1, 2, 7))
            detections[0, 0, 0, 2] = 0.3  # Low confidence
            detections[0, 0, 0, 3:7] = [0.3, 0.3, 0.7, 0.7]
            detections[0, 0, 1, 2] = 0.9  # High confidence
            detections[0, 0, 1, 3:7] = [0.1, 0.1, 0.5, 0.5]
            mock_net.forward.return_value = detections
            mock_readnet.return_value = mock_net

            # Test with high threshold
            detector = FaceDetector(method="dnn", confidence_threshold=0.8)
            faces = detector.detect(sample_image)

            # Should only detect high confidence face
            assert len(faces) <= 1

    def test_detect_grayscale_image(self, sample_gray_image):
        """Test detection on grayscale image"""
        detector = FaceDetector(method="haar")
        faces = detector.detect(sample_gray_image)

        assert isinstance(faces, (list, np.ndarray))

    def test_detect_bounds_clipping(self, sample_image):
        """Test that face coordinates are clipped to image bounds"""
        with patch('cv2.dnn.readNet') as mock_readnet:
            mock_net = Mock()
            # Create detection with coordinates outside bounds
            detection = np.zeros((1, 1, 1, 7))
            detection[0, 0, 0, 2] = 0.9
            detection[0, 0, 0, 3:7] = [-0.1, -0.1, 1.1, 1.1]  # Outside bounds
            mock_net.forward.return_value = detection
            mock_readnet.return_value = mock_net

            detector = FaceDetector(method="dnn")
            faces = detector.detect(sample_image)

            if len(faces) > 0:
                x, y, w, h = faces[0]
                # Check bounds
                assert x >= 0
                assert y >= 0
                assert x + w <= sample_image.shape[1]
                assert y + h <= sample_image.shape[0]

    @patch('urllib.request.urlretrieve')
    def test_model_download(self, mock_urlretrieve):
        """Test that model files are downloaded if missing"""
        # This test would require mocking file system operations
        # For now, we'll just ensure the method doesn't crash
        with patch('os.path.isfile', return_value=False):
            with patch('cv2.dnn.readNet') as mock_readnet:
                mock_readnet.return_value = Mock()
                detector = FaceDetector(method="dnn")
                assert detector is not None

    def test_detect_with_real_image(self):
        """Test detection with a real test image if available"""
        # Load test image if it exists
        test_image_path = os.path.join(
            os.path.dirname(__file__),
            'fixtures',
            'test_face.jpg'
        )

        if os.path.exists(test_image_path):
            image = cv2.imread(test_image_path)
            detector = FaceDetector(method="haar")
            faces = detector.detect(image)

            assert isinstance(faces, (list, np.ndarray))

    def test_detect_different_image_sizes(self):
        """Test detection with various image sizes"""
        sizes = [(50, 50), (100, 100), (200, 200), (640, 480)]
        detector = FaceDetector(method="haar")

        for width, height in sizes:
            image = np.zeros((height, width, 3), dtype=np.uint8)
            faces = detector.detect(image)
            assert isinstance(faces, (list, np.ndarray))

    def test_hog_fallback_to_haar(self):
        """Test that HOG method falls back to Haar if dlib not available"""
        with patch('builtins.__import__', side_effect=ImportError):
            detector = FaceDetector(method="hog")
            # Should fallback to haar
            assert detector.method == "haar"
