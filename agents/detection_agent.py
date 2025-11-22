#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Detection Agent implementations for face detection using multiple methods.

This module provides specialized agents for face detection using:
- DNN (Deep Neural Network)
- HOG (Histogram of Oriented Gradients)
- Haar Cascade
"""

import os
import cv2
import numpy as np
from typing import Dict, Any, List, Tuple
from .base_agent import BaseAgent, AgentType


class DetectionAgent(BaseAgent):
    """
    Base class for face detection agents.

    Provides common functionality for all detection methods.
    """

    def __init__(self, agent_id: str, config: Dict = None):
        """
        Initialize detection agent.

        Args:
            agent_id: Unique identifier for this agent
            config: Configuration dictionary
        """
        super().__init__(agent_id, AgentType.DETECTION, config)
        self.detector = None

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process image to detect faces.

        Args:
            data: Dictionary containing 'image' key with the image to process

        Returns:
            Dictionary with detected faces and metadata
        """
        if 'image' not in data:
            return {'error': 'No image provided', 'faces': []}

        image = data['image']

        try:
            faces = self.detect_faces(image)

            # Update state
            self.state['last_action'] = 'face_detection'
            self.state['faces_detected'] = len(faces)

            return {
                'faces': faces,
                'count': len(faces),
                'method': self.__class__.__name__,
                'agent_id': self.agent_id,
                'success': True
            }

        except Exception as e:
            self.logger.error(f"Face detection failed: {e}")
            self.state['error_count'] += 1
            return {
                'error': str(e),
                'faces': [],
                'count': 0,
                'success': False
            }

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image. Must be implemented by subclasses.

        Args:
            image: Input image (BGR format)

        Returns:
            List of face bounding boxes as (x, y, w, h)
        """
        raise NotImplementedError("Subclasses must implement detect_faces()")


class DNNDetectionAgent(DetectionAgent):
    """
    Face detection agent using OpenCV's DNN detector.

    Uses a pre-trained Caffe model for face detection.
    """

    def __init__(self, agent_id: str = "dnn_detector", config: Dict = None):
        """
        Initialize DNN detection agent.

        Args:
            agent_id: Unique identifier
            config: Configuration including 'confidence_threshold'
        """
        super().__init__(agent_id, config)

        self.confidence_threshold = self.config.get('confidence_threshold', 0.5)

        # Initialize DNN face detector
        model_path = self.config.get('model_path',
                                     os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                  'models', 'face_detector'))

        os.makedirs(model_path, exist_ok=True)

        config_path = os.path.join(model_path, 'deploy.prototxt')
        weights_path = os.path.join(model_path, 'res10_300x300_ssd_iter_140000.caffemodel')

        # Download models if they don't exist
        self._ensure_models_exist(config_path, weights_path)

        # Load the DNN model
        self.detector = cv2.dnn.readNet(weights_path, config_path)
        self.logger.info("DNN detector initialized")

    def _ensure_models_exist(self, config_path: str, weights_path: str):
        """Ensure DNN model files exist."""
        if not os.path.isfile(config_path) or not os.path.isfile(weights_path):
            self.logger.warning("DNN model files not found, attempting download...")

            prototxt_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
            model_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

            try:
                import urllib.request

                if not os.path.isfile(config_path):
                    self.logger.info(f"Downloading {prototxt_url}...")
                    urllib.request.urlretrieve(prototxt_url, config_path)

                if not os.path.isfile(weights_path):
                    self.logger.info(f"Downloading {model_url}...")
                    urllib.request.urlretrieve(model_url, weights_path)

                self.logger.info("Download complete")
            except Exception as e:
                self.logger.error(f"Failed to download model files: {e}")

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using DNN.

        Args:
            image: Input image (BGR format)

        Returns:
            List of face bounding boxes as (x, y, w, h)
        """
        h, w = image.shape[:2]

        # Create a blob from the image
        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300),
                                     [104, 117, 123], False, False)

        # Set the blob as input
        self.detector.setInput(blob)

        # Forward pass
        detections = self.detector.forward()

        # Process detections
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")

                # Ensure box is within image bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                # Convert to (x, y, w, h) format
                faces.append((x1, y1, x2 - x1, y2 - y1))

        return faces


class HOGDetectionAgent(DetectionAgent):
    """
    Face detection agent using dlib's HOG detector.

    Uses Histogram of Oriented Gradients for face detection.
    """

    def __init__(self, agent_id: str = "hog_detector", config: Dict = None):
        """
        Initialize HOG detection agent.

        Args:
            agent_id: Unique identifier
            config: Configuration dictionary
        """
        super().__init__(agent_id, config)

        try:
            import dlib
            self.detector = dlib.get_frontal_face_detector()
            self.logger.info("HOG detector initialized with dlib")
        except ImportError:
            self.logger.warning("dlib not available, falling back to Haar Cascade")
            self.detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.use_dlib = False
        except Exception as e:
            self.logger.error(f"Error initializing dlib: {e}, falling back to Haar Cascade")
            self.detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.use_dlib = False
        else:
            self.use_dlib = True

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using HOG or Haar Cascade.

        Args:
            image: Input image (BGR format)

        Returns:
            List of face bounding boxes as (x, y, w, h)
        """
        if self.use_dlib:
            return self._detect_hog(image)
        else:
            return self._detect_haar(image)

    def _detect_hog(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using dlib's HOG detector."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Detect faces
        dlib_rects = self.detector(gray, 1)

        # Convert to (x, y, w, h) format
        faces = []
        for rect in dlib_rects:
            x = rect.left()
            y = rect.top()
            w = rect.right() - x
            h = rect.bottom() - y
            faces.append((x, y, w, h))

        return faces

    def _detect_haar(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Fallback to Haar Cascade detection."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        return faces


class HaarDetectionAgent(DetectionAgent):
    """
    Face detection agent using OpenCV's Haar Cascade classifier.

    Classic face detection method using Haar-like features.
    """

    def __init__(self, agent_id: str = "haar_detector", config: Dict = None):
        """
        Initialize Haar Cascade detection agent.

        Args:
            agent_id: Unique identifier
            config: Configuration dictionary
        """
        super().__init__(agent_id, config)

        # Load Haar Cascade classifier
        cascade_file = self.config.get('cascade_file',
                                       cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        self.detector = cv2.CascadeClassifier(cascade_file)

        if self.detector.empty():
            raise ValueError(f"Failed to load Haar Cascade from {cascade_file}")

        self.logger.info("Haar Cascade detector initialized")

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces using Haar Cascade.

        Args:
            image: Input image (BGR format)

        Returns:
            List of face bounding boxes as (x, y, w, h)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Detection parameters from config
        scale_factor = self.config.get('scale_factor', 1.1)
        min_neighbors = self.config.get('min_neighbors', 5)
        min_size = tuple(self.config.get('min_size', [30, 30]))

        # Detect faces
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        return faces
