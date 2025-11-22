#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Optimized facial expression classifier with quantization, batch processing, and caching.
Provides improved inference performance for real-time applications.
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from functools import lru_cache
import hashlib
from collections import OrderedDict
import time

from models.improved_classifier import ImprovedExpressionClassifier, EXPRESSION_LABELS


class PredictionCache:
    """
    LRU cache for model predictions to avoid redundant computations.
    """

    def __init__(self, maxsize=256):
        """
        Initialize prediction cache.

        Args:
            maxsize: Maximum number of cached predictions
        """
        self.cache = OrderedDict()
        self.maxsize = maxsize
        self.hits = 0
        self.misses = 0

    def _compute_hash(self, face_data: np.ndarray) -> str:
        """
        Compute hash of face data for cache key.

        Args:
            face_data: Preprocessed face data

        Returns:
            Hash string
        """
        # Use MD5 hash of flattened array
        return hashlib.md5(face_data.tobytes()).hexdigest()

    def get(self, face_data: np.ndarray):
        """
        Get cached prediction if available.

        Args:
            face_data: Preprocessed face data

        Returns:
            Cached prediction or None
        """
        key = self._compute_hash(face_data)

        if key in self.cache:
            # Move to end (most recently used)
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]

        self.misses += 1
        return None

    def put(self, face_data: np.ndarray, prediction):
        """
        Store prediction in cache.

        Args:
            face_data: Preprocessed face data
            prediction: Prediction to cache
        """
        key = self._compute_hash(face_data)

        # Remove oldest item if cache is full
        if len(self.cache) >= self.maxsize:
            self.cache.popitem(last=False)

        self.cache[key] = prediction

    def clear(self):
        """Clear the cache."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0

    def get_stats(self):
        """
        Get cache statistics.

        Returns:
            Dictionary with cache stats
        """
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0

        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'size': len(self.cache),
            'maxsize': self.maxsize
        }


class OptimizedExpressionClassifier(ImprovedExpressionClassifier):
    """
    Optimized expression classifier with quantization, batch processing, and caching.
    """

    def __init__(self, model_path=None, input_shape=(48, 48, 1),
                 confidence_threshold=0.4, use_quantization=False,
                 enable_caching=True, cache_size=256):
        """
        Initialize optimized classifier.

        Args:
            model_path: Path to pre-trained model
            input_shape: Input shape expected by model
            confidence_threshold: Minimum confidence for predictions
            use_quantization: Whether to use quantized model for faster inference
            enable_caching: Whether to enable prediction caching
            cache_size: Size of prediction cache
        """
        super().__init__(model_path, input_shape, confidence_threshold)

        self.use_quantization = use_quantization
        self.enable_caching = enable_caching
        self.quantized_model = None
        self.cache = PredictionCache(maxsize=cache_size) if enable_caching else None

        # Quantize model if requested
        if use_quantization and self.model is not None:
            self.quantize_model()

    def quantize_model(self):
        """
        Convert model to quantized format for faster inference.
        Uses TensorFlow Lite with float16 quantization.
        """
        try:
            print("Quantizing model for faster inference...")

            # Convert to TFLite model with float16 quantization
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]

            # Convert the model
            quantized_tflite_model = converter.convert()

            # Create interpreter
            self.quantized_model = tf.lite.Interpreter(model_content=quantized_tflite_model)
            self.quantized_model.allocate_tensors()

            # Get input and output details
            self.input_details = self.quantized_model.get_input_details()
            self.output_details = self.quantized_model.get_output_details()

            print("Model quantization complete!")
            print(f"  Original model size: {self.model.count_params() * 4 / (1024**2):.2f} MB")
            print(f"  Quantized model size: {len(quantized_tflite_model) / (1024**2):.2f} MB")

        except Exception as e:
            print(f"Error during quantization: {e}")
            print("Falling back to standard model")
            self.use_quantization = False
            self.quantized_model = None

    def save_quantized_model(self, output_path):
        """
        Save quantized model to file.

        Args:
            output_path: Path to save quantized model
        """
        if self.quantized_model is None:
            print("No quantized model to save. Quantize model first.")
            return

        try:
            # Convert to TFLite model
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
            quantized_tflite_model = converter.convert()

            # Save to file
            with open(output_path, 'wb') as f:
                f.write(quantized_tflite_model)

            print(f"Quantized model saved to {output_path}")

        except Exception as e:
            print(f"Error saving quantized model: {e}")

    def load_quantized_model(self, model_path):
        """
        Load quantized model from file.

        Args:
            model_path: Path to quantized model file
        """
        try:
            self.quantized_model = tf.lite.Interpreter(model_path=model_path)
            self.quantized_model.allocate_tensors()

            self.input_details = self.quantized_model.get_input_details()
            self.output_details = self.quantized_model.get_output_details()

            self.use_quantization = True
            print(f"Loaded quantized model from {model_path}")

        except Exception as e:
            print(f"Error loading quantized model: {e}")
            self.use_quantization = False
            self.quantized_model = None

    def predict(self, face_image, apply_correction=True, use_cache=True):
        """
        Predict expression with caching support.

        Args:
            face_image: Input face image
            apply_correction: Whether to apply bias correction
            use_cache: Whether to use cached predictions

        Returns:
            Tuple of (expression_label, probabilities_dict)
        """
        # Preprocess the face image
        processed_image = self._preprocess_face(face_image)

        # Check cache first
        if self.enable_caching and use_cache:
            cached_result = self.cache.get(processed_image)
            if cached_result is not None:
                return cached_result

        # Make prediction using appropriate model
        if self.use_quantization and self.quantized_model is not None:
            prediction = self._predict_quantized(processed_image)
        else:
            prediction = self._predict_standard(processed_image)

        # Apply corrections
        if apply_correction:
            prediction = self._apply_corrections(face_image, prediction)

        # Get expression and probabilities
        expression_idx = np.argmax(prediction)
        expression = EXPRESSION_LABELS[expression_idx]

        # Apply confidence threshold
        max_prob = prediction[expression_idx]
        if max_prob < self.confidence_threshold:
            expression = "uncertain"

        # Create probabilities dictionary
        probabilities = {label: float(prob) for label, prob in zip(EXPRESSION_LABELS, prediction)}

        result = (expression, probabilities)

        # Cache the result
        if self.enable_caching:
            self.cache.put(processed_image, result)

        return result

    def _predict_standard(self, processed_image):
        """
        Make prediction using standard Keras model.

        Args:
            processed_image: Preprocessed face image

        Returns:
            Prediction array
        """
        prediction = self.model.predict(processed_image, verbose=0)[0]
        return prediction

    def _predict_quantized(self, processed_image):
        """
        Make prediction using quantized TFLite model.

        Args:
            processed_image: Preprocessed face image

        Returns:
            Prediction array
        """
        # Set input tensor
        self.quantized_model.set_tensor(
            self.input_details[0]['index'],
            processed_image.astype(np.float32)
        )

        # Run inference
        self.quantized_model.invoke()

        # Get output tensor
        prediction = self.quantized_model.get_tensor(self.output_details[0]['index'])[0]

        return prediction

    def _apply_corrections(self, face_image, prediction):
        """
        Apply bias corrections to prediction.

        Args:
            face_image: Original face image
            prediction: Raw prediction array

        Returns:
            Corrected prediction array
        """
        # Check for glasses
        has_glasses = self._detect_glasses(face_image)

        if has_glasses and prediction[1] > 0.3:  # High "disgust" prediction with glasses
            prediction[1] *= 0.7

            # Increase happy probability if smiling
            is_smiling = self._detect_smile(face_image)
            if is_smiling:
                prediction[3] = max(prediction[3] * 1.5, prediction[3] + 0.2)

        # Normalize probabilities
        prediction = prediction / np.sum(prediction)

        return prediction

    def predict_batch(self, face_images, apply_correction=True, use_cache=True):
        """
        Predict expressions for a batch of faces (more efficient).

        Args:
            face_images: List of face images
            apply_correction: Whether to apply bias correction
            use_cache: Whether to use cached predictions

        Returns:
            List of tuples (expression_label, probabilities_dict)
        """
        if not face_images:
            return []

        results = []
        uncached_indices = []
        uncached_images = []

        # Check cache for each image
        for i, face_image in enumerate(face_images):
            processed_image = self._preprocess_face(face_image)

            if self.enable_caching and use_cache:
                cached_result = self.cache.get(processed_image)
                if cached_result is not None:
                    results.append(cached_result)
                    continue

            uncached_indices.append(i)
            uncached_images.append(processed_image)
            results.append(None)  # Placeholder

        # Batch predict uncached images
        if uncached_images:
            batch_data = np.vstack(uncached_images)

            if self.use_quantization and self.quantized_model is not None:
                # TFLite doesn't support batch prediction directly
                # Predict one by one (still faster than without quantization)
                predictions = [self._predict_quantized(img) for img in uncached_images]
            else:
                predictions = self.model.predict(batch_data, verbose=0)

            # Process predictions
            for idx, face_idx in enumerate(uncached_indices):
                prediction = predictions[idx]

                # Apply corrections if needed
                if apply_correction:
                    prediction = self._apply_corrections(face_images[face_idx], prediction)

                # Get expression and probabilities
                expression_idx = np.argmax(prediction)
                expression = EXPRESSION_LABELS[expression_idx]

                max_prob = prediction[expression_idx]
                if max_prob < self.confidence_threshold:
                    expression = "uncertain"

                probabilities = {label: float(prob) for label, prob in zip(EXPRESSION_LABELS, prediction)}

                result = (expression, probabilities)
                results[face_idx] = result

                # Cache the result
                if self.enable_caching:
                    self.cache.put(uncached_images[idx], result)

        return results

    def get_cache_stats(self):
        """
        Get cache statistics.

        Returns:
            Dictionary with cache stats or None if caching disabled
        """
        if self.cache is None:
            return None
        return self.cache.get_stats()

    def clear_cache(self):
        """Clear prediction cache."""
        if self.cache:
            self.cache.clear()

    def benchmark(self, face_image, iterations=100):
        """
        Benchmark prediction performance.

        Args:
            face_image: Test face image
            iterations: Number of iterations to run

        Returns:
            Dictionary with benchmark results
        """
        print(f"\nBenchmarking classifier ({iterations} iterations)...")

        # Preprocess once
        processed_image = self._preprocess_face(face_image)

        # Benchmark standard model
        standard_times = []
        for _ in range(iterations):
            start = time.perf_counter()
            self._predict_standard(processed_image)
            end = time.perf_counter()
            standard_times.append(end - start)

        standard_avg = np.mean(standard_times) * 1000  # Convert to ms

        # Benchmark quantized model if available
        quantized_avg = None
        if self.use_quantization and self.quantized_model is not None:
            quantized_times = []
            for _ in range(iterations):
                start = time.perf_counter()
                self._predict_quantized(processed_image)
                end = time.perf_counter()
                quantized_times.append(end - start)

            quantized_avg = np.mean(quantized_times) * 1000

        # Benchmark with caching
        cache_avg = None
        if self.enable_caching:
            # Warm up cache
            self.predict(face_image, use_cache=True)

            cache_times = []
            for _ in range(iterations):
                start = time.perf_counter()
                self.predict(face_image, use_cache=True)
                end = time.perf_counter()
                cache_times.append(end - start)

            cache_avg = np.mean(cache_times) * 1000

        results = {
            'standard_inference_ms': standard_avg,
            'quantized_inference_ms': quantized_avg,
            'cached_inference_ms': cache_avg,
            'iterations': iterations
        }

        print("\nBenchmark Results:")
        print(f"  Standard model: {standard_avg:.3f} ms")
        if quantized_avg:
            speedup = standard_avg / quantized_avg
            print(f"  Quantized model: {quantized_avg:.3f} ms ({speedup:.2f}x faster)")
        if cache_avg:
            speedup = standard_avg / cache_avg
            print(f"  With caching: {cache_avg:.3f} ms ({speedup:.2f}x faster)")

        if self.cache:
            cache_stats = self.get_cache_stats()
            print(f"\nCache Statistics:")
            print(f"  Hits: {cache_stats['hits']}")
            print(f"  Misses: {cache_stats['misses']}")
            print(f"  Hit rate: {cache_stats['hit_rate']:.2%}")

        return results


class ModelOptimizer:
    """
    Utility class for model optimization operations.
    """

    @staticmethod
    def quantize_model(model, output_path):
        """
        Quantize a Keras model to TFLite with float16 quantization.

        Args:
            model: Keras model to quantize
            output_path: Path to save quantized model

        Returns:
            Size reduction ratio
        """
        try:
            # Convert to TFLite with quantization
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]

            quantized_model = converter.convert()

            # Save to file
            with open(output_path, 'wb') as f:
                f.write(quantized_model)

            # Calculate size reduction
            original_size = model.count_params() * 4  # 4 bytes per float32
            quantized_size = len(quantized_model)
            reduction_ratio = quantized_size / original_size

            print(f"Model quantization complete:")
            print(f"  Original size: {original_size / (1024**2):.2f} MB")
            print(f"  Quantized size: {quantized_size / (1024**2):.2f} MB")
            print(f"  Reduction: {(1 - reduction_ratio) * 100:.1f}%")

            return reduction_ratio

        except Exception as e:
            print(f"Error quantizing model: {e}")
            return None

    @staticmethod
    def prune_model(model, target_sparsity=0.5):
        """
        Apply pruning to reduce model size (TensorFlow Model Optimization).

        Args:
            model: Keras model to prune
            target_sparsity: Target sparsity level (0-1)

        Returns:
            Pruned model
        """
        try:
            import tensorflow_model_optimization as tfmot

            # Define pruning schedule
            pruning_schedule = tfmot.sparsity.keras.PolynomialDecay(
                initial_sparsity=0.0,
                final_sparsity=target_sparsity,
                begin_step=0,
                end_step=1000
            )

            # Apply pruning
            pruned_model = tfmot.sparsity.keras.prune_low_magnitude(
                model,
                pruning_schedule=pruning_schedule
            )

            print(f"Model pruning applied with target sparsity: {target_sparsity}")
            return pruned_model

        except ImportError:
            print("TensorFlow Model Optimization not available.")
            print("Install with: pip install tensorflow-model-optimization")
            return model
        except Exception as e:
            print(f"Error pruning model: {e}")
            return model
