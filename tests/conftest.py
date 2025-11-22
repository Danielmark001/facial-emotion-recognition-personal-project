#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pytest configuration and shared fixtures
"""

import os
import sys
import pytest
import numpy as np
import cv2

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory):
    """Create a temporary directory for test data"""
    data_dir = tmp_path_factory.mktemp("test_data")
    return data_dir


@pytest.fixture(scope="session")
def sample_test_face(test_data_dir):
    """Create a sample test face image"""
    face_image = np.random.randint(100, 200, (100, 100, 3), dtype=np.uint8)

    # Add a face-like pattern
    cv2.circle(face_image, (40, 30), 5, (255, 255, 255), -1)  # Left eye
    cv2.circle(face_image, (60, 30), 5, (255, 255, 255), -1)  # Right eye
    cv2.ellipse(face_image, (50, 60), (15, 8), 0, 0, 180, (255, 255, 255), 2)  # Smile

    # Save to test data directory
    face_path = test_data_dir / "test_face.jpg"
    cv2.imwrite(str(face_path), face_image)

    return str(face_path)


@pytest.fixture
def sample_image():
    """Create a sample image for testing"""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_face_roi():
    """Create a sample face ROI"""
    return np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)


@pytest.fixture
def sample_grayscale_face():
    """Create a sample grayscale face image"""
    return np.random.randint(0, 255, (48, 48), dtype=np.uint8)


@pytest.fixture
def sample_color_face():
    """Create a sample color face image"""
    return np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)


@pytest.fixture
def mock_probabilities():
    """Create mock probability distribution"""
    return {
        'angry': 0.1,
        'disgust': 0.05,
        'fear': 0.1,
        'happy': 0.5,
        'sad': 0.1,
        'surprise': 0.1,
        'neutral': 0.05
    }


def pytest_configure(config):
    """Configure pytest with custom markers"""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "performance: marks tests as performance benchmarks"
    )
