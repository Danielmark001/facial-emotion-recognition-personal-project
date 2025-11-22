#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Facial expression classification model with attention mechanism.
Uses spatial attention to focus on important facial regions.
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau


EXPRESSION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']


class AttentionLayer(layers.Layer):
    """Spatial attention mechanism layer."""

    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        """Build the attention layer."""
        self.conv1 = layers.Conv2D(
            filters=input_shape[-1] // 8,
            kernel_size=1,
            padding='same',
            activation='relu'
        )
        self.conv2 = layers.Conv2D(
            filters=input_shape[-1],
            kernel_size=1,
            padding='same',
            activation='sigmoid'
        )
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs):
        """Apply attention mechanism."""
        # Generate attention map
        attention = self.conv1(inputs)
        attention = self.conv2(attention)

        # Apply attention to input
        return inputs * attention

    def get_config(self):
        """Get layer configuration."""
        config = super(AttentionLayer, self).get_config()
        return config


class ChannelAttention(layers.Layer):
    """Channel attention mechanism layer."""

    def __init__(self, ratio=8, **kwargs):
        super(ChannelAttention, self).__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        """Build the channel attention layer."""
        self.channels = input_shape[-1]
        self.shared_dense_one = layers.Dense(
            self.channels // self.ratio,
            activation='relu',
            kernel_initializer='he_normal',
            use_bias=True
        )
        self.shared_dense_two = layers.Dense(
            self.channels,
            kernel_initializer='he_normal',
            use_bias=True
        )
        super(ChannelAttention, self).build(input_shape)

    def call(self, inputs):
        """Apply channel attention."""
        # Global average pooling
        avg_pool = layers.GlobalAveragePooling2D()(inputs)
        avg_pool = layers.Reshape((1, 1, self.channels))(avg_pool)
        avg_pool = self.shared_dense_one(avg_pool)
        avg_pool = self.shared_dense_two(avg_pool)

        # Global max pooling
        max_pool = layers.GlobalMaxPooling2D()(inputs)
        max_pool = layers.Reshape((1, 1, self.channels))(max_pool)
        max_pool = self.shared_dense_one(max_pool)
        max_pool = self.shared_dense_two(max_pool)

        # Combine and apply sigmoid
        attention = layers.Add()([avg_pool, max_pool])
        attention = layers.Activation('sigmoid')(attention)

        return layers.Multiply()([inputs, attention])

    def get_config(self):
        """Get layer configuration."""
        config = super(ChannelAttention, self).get_config()
        config.update({"ratio": self.ratio})
        return config


class AttentionClassifier:
    """Facial expression classifier with attention mechanism."""

    def __init__(self, model_path=None, input_shape=(48, 48, 1)):
        """
        Initialize the attention-based classifier.

        Args:
            model_path: Path to pre-trained model file
            input_shape: Input shape expected by the model
        """
        self.input_shape = input_shape
        self.model = None

        if model_path and os.path.isfile(model_path):
            # Load existing model with custom objects
            try:
                self.model = models.load_model(
                    model_path,
                    custom_objects={
                        'AttentionLayer': AttentionLayer,
                        'ChannelAttention': ChannelAttention
                    }
                )
                print(f"Loaded model from {model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                self.model = self._build_model()
                print("Created new model (untrained)")
        else:
            self.model = self._build_model()
            print("Created new attention model (untrained)")

    def _build_model(self):
        """
        Build CNN model with attention mechanism.

        Returns:
            Compiled model with attention layers
        """
        inputs = layers.Input(shape=self.input_shape)

        # First convolutional block
        x = layers.Conv2D(64, (3, 3), padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(64, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Apply channel attention
        x = ChannelAttention(ratio=8)(x)

        # Second convolutional block
        x = layers.Conv2D(128, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(128, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Apply spatial attention
        x = AttentionLayer()(x)

        # Third convolutional block
        x = layers.Conv2D(256, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(256, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Apply channel attention again
        x = ChannelAttention(ratio=8)(x)

        # Fourth convolutional block
        x = layers.Conv2D(512, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.3)(x)

        # Global pooling and dense layers
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)

        # Output layer
        outputs = layers.Dense(len(EXPRESSION_LABELS), activation='softmax')(x)

        # Create model
        model = Model(inputs=inputs, outputs=outputs)

        # Compile model
        model.compile(
            loss='categorical_crossentropy',
            optimizer=Adam(learning_rate=0.0001),
            metrics=['accuracy']
        )

        return model

    def train(self, X_train, y_train, X_val=None, y_val=None,
              batch_size=32, epochs=50, model_save_path=None):
        """
        Train the model on the provided data.

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            batch_size: Batch size for training
            epochs: Number of epochs to train
            model_save_path: Path to save the trained model

        Returns:
            Training history
        """
        if self.model is None:
            self.model = self._build_model()

        # Define callbacks
        callbacks = []

        # ModelCheckpoint
        if model_save_path:
            checkpoint = ModelCheckpoint(
                model_save_path,
                monitor='val_accuracy' if X_val is not None else 'accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            )
            callbacks.append(checkpoint)

        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss' if X_val is not None else 'loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)

        # Learning rate reduction
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss' if X_val is not None else 'loss',
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)

        # Train the model
        history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val) if X_val is not None and y_val is not None else None,
            callbacks=callbacks,
            verbose=1
        )

        return history

    def predict(self, face_image):
        """
        Predict expression for a face image.

        Args:
            face_image: Input face image

        Returns:
            Tuple of (expression_label, probabilities_dict)
        """
        if self.model is None:
            raise ValueError("Model not initialized. Load or train a model first.")

        # Preprocess the face image
        processed_image = self._preprocess_face(face_image)

        # Make prediction
        prediction = self.model.predict(processed_image, verbose=0)[0]

        # Get the most likely expression
        expression_idx = np.argmax(prediction)
        expression = EXPRESSION_LABELS[expression_idx]

        # Create a dictionary of expression probabilities
        probabilities = {label: float(prob) for label, prob in zip(EXPRESSION_LABELS, prediction)}

        return expression, probabilities

    def predict_batch(self, face_images):
        """
        Predict expressions for a batch of face images.

        Args:
            face_images: Batch of preprocessed face images

        Returns:
            Array of prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not initialized. Load or train a model first.")

        return self.model.predict(face_images, verbose=0)

    def _preprocess_face(self, face_image):
        """
        Preprocess face image for model input.

        Args:
            face_image: Input face image

        Returns:
            Preprocessed image ready for model input
        """
        # Convert to grayscale if image is colored
        if len(face_image.shape) == 3 and face_image.shape[2] > 1:
            gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray_face = face_image

        # Resize to model input size
        resized_face = cv2.resize(gray_face, (self.input_shape[0], self.input_shape[1]))

        # Apply histogram equalization
        equalized_face = cv2.equalizeHist(resized_face)

        # Normalize pixel values to [0, 1]
        normalized_face = equalized_face / 255.0

        # Reshape to model input shape with batch dimension
        input_face = normalized_face.reshape(1, self.input_shape[0], self.input_shape[1], self.input_shape[2])

        return input_face

    def save(self, model_path):
        """
        Save the model to disk.

        Args:
            model_path: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Initialize or train a model first.")

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        # Save the model
        self.model.save(model_path)
        print(f"Model saved to {model_path}")

    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.

        Args:
            X_test: Test features
            y_test: Test labels

        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not initialized. Load or train a model first.")

        # Evaluate the model
        results = self.model.evaluate(X_test, y_test, verbose=0)

        # Create a dictionary of metrics
        metrics = {metric: value for metric, value in zip(self.model.metrics_names, results)}

        return metrics

    def get_attention_maps(self, face_image, layer_name=None):
        """
        Extract attention maps for visualization.

        Args:
            face_image: Input face image
            layer_name: Name of attention layer to visualize (optional)

        Returns:
            Attention maps
        """
        if self.model is None:
            raise ValueError("Model not initialized.")

        # Preprocess image
        processed_image = self._preprocess_face(face_image)

        # Find attention layers
        attention_layers = [layer for layer in self.model.layers
                            if 'attention' in layer.name.lower()]

        if not attention_layers:
            print("No attention layers found in the model.")
            return None

        # Create a model to output attention maps
        if layer_name:
            layer = self.model.get_layer(layer_name)
        else:
            layer = attention_layers[0]

        attention_model = Model(inputs=self.model.input, outputs=layer.output)

        # Get attention maps
        attention_output = attention_model.predict(processed_image, verbose=0)

        return attention_output
