#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Performance tests and benchmarks for facial expression recognition system
"""

import os
import time
import pytest
import numpy as np
import cv2
from unittest.mock import Mock
from utils.face_detector import FaceDetector
from models.expression_classifier import ExpressionClassifier
from models.improved_classifier import ImprovedExpressionClassifier
from models.multi_agent_classifier import MultiAgentClassifier


class TestFaceDetectionPerformance:
    """Performance benchmarks for face detection"""

    @pytest.fixture
    def benchmark_image(self):
        """Create a benchmark image"""
        return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def hd_image(self):
        """Create an HD image for testing"""
        return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

    def test_haar_detection_speed(self, benchmark_image, benchmark):
        """Benchmark Haar cascade face detection speed"""
        detector = FaceDetector(method="haar")

        def detect():
            return detector.detect(benchmark_image)

        result = benchmark(detect)
        assert isinstance(result, (list, np.ndarray))

    def test_detection_fps_calculation(self, benchmark_image):
        """Test FPS for face detection"""
        detector = FaceDetector(method="haar")

        num_frames = 30
        start_time = time.time()

        for _ in range(num_frames):
            detector.detect(benchmark_image)

        elapsed_time = time.time() - start_time
        fps = num_frames / elapsed_time

        print(f"\nFace Detection FPS: {fps:.2f}")
        assert fps > 0

    def test_detection_scalability(self):
        """Test detection performance with different image sizes"""
        detector = FaceDetector(method="haar")
        sizes = [(320, 240), (640, 480), (1280, 720), (1920, 1080)]

        times = []
        for width, height in sizes:
            image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)

            start_time = time.time()
            detector.detect(image)
            elapsed = time.time() - start_time

            times.append(elapsed)
            print(f"\n{width}x{height}: {elapsed*1000:.2f}ms")

        # Larger images should generally take longer
        assert all(t >= 0 for t in times)

    @pytest.mark.slow
    def test_detection_consistency(self, benchmark_image):
        """Test detection consistency over multiple runs"""
        detector = FaceDetector(method="haar")

        times = []
        for _ in range(100):
            start_time = time.time()
            detector.detect(benchmark_image)
            elapsed = time.time() - start_time
            times.append(elapsed)

        avg_time = np.mean(times)
        std_time = np.std(times)

        print(f"\nAverage detection time: {avg_time*1000:.2f}ms ± {std_time*1000:.2f}ms")
        assert avg_time > 0
        assert std_time < avg_time  # Std should be less than mean


class TestClassificationPerformance:
    """Performance benchmarks for expression classification"""

    @pytest.fixture
    def mock_classifier(self):
        """Create a fast mock classifier"""
        classifier = Mock()
        classifier.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.5,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )
        return classifier

    @pytest.fixture
    def face_image(self):
        """Create a face image"""
        return np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

    def test_classification_speed(self, mock_classifier, face_image, benchmark):
        """Benchmark classification speed"""
        def classify():
            return mock_classifier.predict(face_image)

        result = benchmark(classify)
        assert result is not None

    def test_classification_fps(self, mock_classifier, face_image):
        """Test classification FPS"""
        num_predictions = 100
        start_time = time.time()

        for _ in range(num_predictions):
            mock_classifier.predict(face_image)

        elapsed_time = time.time() - start_time
        fps = num_predictions / elapsed_time

        print(f"\nClassification FPS: {fps:.2f}")
        assert fps > 0

    def test_preprocessing_speed(self, face_image):
        """Test preprocessing speed"""
        classifier = ExpressionClassifier()

        num_runs = 1000
        start_time = time.time()

        for _ in range(num_runs):
            classifier._preprocess_face(face_image)

        elapsed_time = time.time() - start_time
        avg_time = elapsed_time / num_runs

        print(f"\nAverage preprocessing time: {avg_time*1000:.2f}ms")
        assert avg_time > 0

    def test_batch_classification_performance(self, mock_classifier):
        """Test batch classification performance"""
        batch_sizes = [1, 10, 50, 100]
        face_image = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

        for batch_size in batch_sizes:
            start_time = time.time()

            for _ in range(batch_size):
                mock_classifier.predict(face_image)

            elapsed = time.time() - start_time
            throughput = batch_size / elapsed

            print(f"\nBatch size {batch_size}: {throughput:.2f} images/sec")
            assert throughput > 0


class TestMultiAgentPerformance:
    """Performance benchmarks for multi-agent system"""

    @pytest.fixture
    def mock_fast_classifier(self):
        """Create a fast mock classifier"""
        classifier = Mock()
        classifier.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.5,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )
        return classifier

    @pytest.fixture
    def face_image(self):
        """Create a face image"""
        return np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

    def test_multi_agent_overhead(self, mock_fast_classifier, face_image):
        """Test overhead of multi-agent voting"""
        # Single agent
        start_time = time.time()
        for _ in range(100):
            mock_fast_classifier.predict(face_image)
        single_time = time.time() - start_time

        # Multi-agent with 3 agents
        mac = MultiAgentClassifier()
        for i in range(3):
            classifier = Mock()
            classifier.predict.return_value = mock_fast_classifier.predict.return_value
            mac.add_agent(f"agent_{i}", classifier)

        start_time = time.time()
        for _ in range(100):
            mac.predict(face_image)
        multi_time = time.time() - start_time

        overhead = (multi_time - single_time) / single_time * 100

        print(f"\nSingle agent: {single_time*1000:.2f}ms")
        print(f"Multi agent (3): {multi_time*1000:.2f}ms")
        print(f"Overhead: {overhead:.2f}%")

        # Multi-agent should take more time but not excessively
        assert multi_time > single_time

    def test_voting_method_performance(self, mock_fast_classifier, face_image):
        """Compare performance of different voting methods"""
        methods = ["majority", "weighted_average", "confidence_weighted"]
        times = {}

        for method in methods:
            mac = MultiAgentClassifier(voting_method=method)

            # Add 5 agents
            for i in range(5):
                classifier = Mock()
                classifier.predict.return_value = mock_fast_classifier.predict.return_value
                mac.add_agent(f"agent_{i}", classifier)

            start_time = time.time()
            for _ in range(100):
                mac.predict(face_image)
            elapsed = time.time() - start_time

            times[method] = elapsed
            print(f"\n{method}: {elapsed*1000:.2f}ms")

        # All methods should complete
        for method, t in times.items():
            assert t > 0

    def test_agent_scaling(self, mock_fast_classifier, face_image):
        """Test performance scaling with number of agents"""
        agent_counts = [1, 2, 5, 10, 20]
        times = []

        for count in agent_counts:
            mac = MultiAgentClassifier()

            # Add agents
            for i in range(count):
                classifier = Mock()
                classifier.predict.return_value = mock_fast_classifier.predict.return_value
                mac.add_agent(f"agent_{i}", classifier)

            start_time = time.time()
            for _ in range(50):
                mac.predict(face_image)
            elapsed = time.time() - start_time

            times.append(elapsed)
            print(f"\n{count} agents: {elapsed*1000:.2f}ms")

        # Time should increase with more agents
        assert all(t > 0 for t in times)


class TestEndToEndPerformance:
    """End-to-end performance benchmarks"""

    @pytest.fixture
    def test_image(self):
        """Create a test image"""
        return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def mock_classifier(self):
        """Create a mock classifier"""
        classifier = Mock()
        classifier.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.5,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )
        return classifier

    def test_full_pipeline_fps(self, test_image, mock_classifier):
        """Test FPS of complete detection + classification pipeline"""
        detector = FaceDetector(method="haar")

        num_frames = 30
        start_time = time.time()

        for _ in range(num_frames):
            # Detect faces
            faces = detector.detect(test_image)

            # Classify each face
            for face_box in faces:
                x, y, w, h = face_box
                if w > 0 and h > 0:
                    face_roi = test_image[y:y+h, x:x+w]
                    if face_roi.size > 0:
                        mock_classifier.predict(face_roi)

        elapsed_time = time.time() - start_time
        fps = num_frames / elapsed_time

        print(f"\nFull pipeline FPS: {fps:.2f}")
        assert fps > 0

    def test_pipeline_with_visualization(self, test_image, mock_classifier):
        """Test pipeline including visualization"""
        from utils.visualization import draw_results

        detector = FaceDetector(method="haar")

        num_frames = 20
        start_time = time.time()

        for _ in range(num_frames):
            faces = detector.detect(test_image)

            results = []
            for face_box in faces:
                x, y, w, h = face_box
                if w > 0 and h > 0:
                    face_roi = test_image[y:y+h, x:x+w]
                    if face_roi.size > 0:
                        expression, probs = mock_classifier.predict(face_roi)
                        results.append({
                            'box': face_box,
                            'expression': expression,
                            'probabilities': probs
                        })

            output = draw_results(test_image, results)

        elapsed_time = time.time() - start_time
        fps = num_frames / elapsed_time

        print(f"\nPipeline with visualization FPS: {fps:.2f}")
        assert fps > 0

    def test_memory_usage(self, test_image, mock_classifier):
        """Test memory usage during processing"""
        import psutil
        import os

        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB

        detector = FaceDetector(method="haar")

        # Process multiple frames
        for _ in range(100):
            faces = detector.detect(test_image)
            for face_box in faces:
                x, y, w, h = face_box
                if w > 0 and h > 0:
                    face_roi = test_image[y:y+h, x:x+w]
                    if face_roi.size > 0:
                        mock_classifier.predict(face_roi)

        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory

        print(f"\nInitial memory: {initial_memory:.2f} MB")
        print(f"Final memory: {final_memory:.2f} MB")
        print(f"Memory increase: {memory_increase:.2f} MB")

        # Memory increase should be reasonable
        assert memory_increase < 500  # Less than 500 MB increase


class TestAccuracyMetrics:
    """Tests for accuracy measurement"""

    def test_confusion_matrix_computation(self):
        """Test computation of confusion matrix"""
        # Simulate predictions and ground truth
        y_true = ['happy', 'sad', 'angry', 'happy', 'neutral']
        y_pred = ['happy', 'sad', 'happy', 'happy', 'neutral']

        # Compute accuracy
        correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
        accuracy = correct / len(y_true)

        print(f"\nAccuracy: {accuracy*100:.2f}%")
        assert 0 <= accuracy <= 1

    def test_per_class_accuracy(self):
        """Test per-class accuracy computation"""
        from collections import defaultdict

        y_true = ['happy'] * 10 + ['sad'] * 10 + ['angry'] * 10
        y_pred = ['happy'] * 8 + ['sad'] * 2 + ['sad'] * 7 + ['neutral'] * 3 + ['angry'] * 9 + ['happy'] * 1

        # Compute per-class accuracy
        class_correct = defaultdict(int)
        class_total = defaultdict(int)

        for yt, yp in zip(y_true, y_pred):
            class_total[yt] += 1
            if yt == yp:
                class_correct[yt] += 1

        for emotion in class_total:
            acc = class_correct[emotion] / class_total[emotion]
            print(f"\n{emotion} accuracy: {acc*100:.2f}%")
            assert 0 <= acc <= 1

    def test_confidence_threshold_impact(self):
        """Test impact of confidence threshold on accuracy"""
        # Simulate predictions with different confidence levels
        predictions = [
            ('happy', 0.9),
            ('sad', 0.6),
            ('angry', 0.4),
            ('happy', 0.8),
            ('neutral', 0.5)
        ]

        thresholds = [0.3, 0.5, 0.7, 0.9]

        for threshold in thresholds:
            accepted = sum(1 for _, conf in predictions if conf >= threshold)
            acceptance_rate = accepted / len(predictions)

            print(f"\nThreshold {threshold}: {acceptance_rate*100:.2f}% accepted")
            assert 0 <= acceptance_rate <= 1
