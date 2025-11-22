#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Facial expression classification model based on ResNet architecture.
Supports transfer learning from pre-trained models (VGG16, ResNet50, EfficientNet).
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Model
from tensorflow.keras.applications import (
    ResNet50, VGG16, EfficientNetB0, EfficientNetB3,
    MobileNetV2
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau


EXPRESSION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']


class ResidualBlock(layers.Layer):
    """Residual block for custom ResNet architecture."""

    def __init__(self, filters, stride=1, **kwargs):
        super(ResidualBlock, self).__init__(**kwargs)
        self.filters = filters
        self.stride = stride

    def build(self, input_shape):
        """Build the residual block."""
        self.conv1 = layers.Conv2D(self.filters, (3, 3), strides=self.stride, padding='same')
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(self.filters, (3, 3), padding='same')
        self.bn2 = layers.BatchNormalization()

        # Shortcut connection
        if self.stride != 1 or input_shape[-1] != self.filters:
            self.shortcut = layers.Conv2D(self.filters, (1, 1), strides=self.stride, padding='same')
            self.bn_shortcut = layers.BatchNormalization()
        else:
            self.shortcut = None

        super(ResidualBlock, self).build(input_shape)

    def call(self, inputs, training=False):
        """Forward pass through residual block."""
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = layers.Activation('relu')(x)

        x = self.conv2(x)
        x = self.bn2(x, training=training)

        # Shortcut connection
        if self.shortcut is not None:
            shortcut = self.shortcut(inputs)
            shortcut = self.bn_shortcut(shortcut, training=training)
        else:
            shortcut = inputs

        x = layers.Add()([x, shortcut])
        x = layers.Activation('relu')(x)

        return x

    def get_config(self):
        """Get layer configuration."""
        config = super(ResidualBlock, self).get_config()
        config.update({
            "filters": self.filters,
            "stride": self.stride
        })
        return config


class ResNetClassifier:
    """Facial expression classifier based on ResNet architecture."""

    def __init__(self, model_path=None, input_shape=(48, 48, 1),
                 use_pretrained=None, freeze_base=True):
        """
        Initialize the ResNet-based classifier.

        Args:
            model_path: Path to pre-trained model file
            input_shape: Input shape expected by the model
            use_pretrained: Pre-trained model to use ('resnet50', 'vgg16', 'efficientnet', 'mobilenet', or None)
            freeze_base: Whether to freeze pre-trained base layers
        """
        self.input_shape = input_shape
        self.model = None
        self.use_pretrained = use_pretrained
        self.freeze_base = freeze_base

        if model_path and os.path.isfile(model_path):
            # Load existing model
            try:
                self.model = models.load_model(
                    model_path,
                    custom_objects={'ResidualBlock': ResidualBlock}
                )
                print(f"Loaded model from {model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                self.model = self._build_model()
                print("Created new model (untrained)")
        else:
            self.model = self._build_model()
            print(f"Created new ResNet model (untrained) - Pre-trained: {use_pretrained}")

    def _build_model(self):
        """
        Build ResNet model architecture.

        Returns:
            Compiled ResNet model
        """
        if self.use_pretrained:
            return self._build_transfer_learning_model()
        else:
            return self._build_custom_resnet()

    def _build_custom_resnet(self):
        """
        Build custom ResNet architecture from scratch.

        Returns:
            Compiled custom ResNet model
        """
        inputs = layers.Input(shape=self.input_shape)

        # Initial convolution
        x = layers.Conv2D(64, (7, 7), strides=2, padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((3, 3), strides=2, padding='same')(x)

        # Residual blocks - Stage 1
        x = ResidualBlock(64)(x)
        x = ResidualBlock(64)(x)
        x = layers.Dropout(0.2)(x)

        # Residual blocks - Stage 2
        x = ResidualBlock(128, stride=2)(x)
        x = ResidualBlock(128)(x)
        x = layers.Dropout(0.3)(x)

        # Residual blocks - Stage 3
        x = ResidualBlock(256, stride=2)(x)
        x = ResidualBlock(256)(x)
        x = layers.Dropout(0.3)(x)

        # Residual blocks - Stage 4
        x = ResidualBlock(512, stride=2)(x)
        x = ResidualBlock(512)(x)
        x = layers.Dropout(0.4)(x)

        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)

        # Dense layers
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

    def _build_transfer_learning_model(self):
        """
        Build model using transfer learning from pre-trained networks.

        Returns:
            Compiled transfer learning model
        """
        # Adjust input shape for pre-trained models (need 3 channels)
        if self.input_shape[-1] == 1:
            # Grayscale to RGB
            input_layer = layers.Input(shape=self.input_shape)
            x = layers.Conv2D(3, (1, 1), padding='same')(input_layer)
            rgb_input = x
        else:
            input_layer = layers.Input(shape=self.input_shape)
            rgb_input = input_layer

        # Resize if needed (pre-trained models expect at least 32x32)
        if self.input_shape[0] < 32 or self.input_shape[1] < 32:
            x = layers.UpSampling2D(size=(2, 2))(rgb_input)
        else:
            x = rgb_input

        # Load pre-trained base model
        if self.use_pretrained == 'resnet50':
            base_model = ResNet50(
                weights='imagenet',
                include_top=False,
                input_tensor=x
            )
        elif self.use_pretrained == 'vgg16':
            base_model = VGG16(
                weights='imagenet',
                include_top=False,
                input_tensor=x
            )
        elif self.use_pretrained == 'efficientnet':
            base_model = EfficientNetB0(
                weights='imagenet',
                include_top=False,
                input_tensor=x
            )
        elif self.use_pretrained == 'efficientnet_b3':
            base_model = EfficientNetB3(
                weights='imagenet',
                include_top=False,
                input_tensor=x
            )
        elif self.use_pretrained == 'mobilenet':
            base_model = MobileNetV2(
                weights='imagenet',
                include_top=False,
                input_tensor=x
            )
        else:
            raise ValueError(f"Unknown pre-trained model: {self.use_pretrained}")

        # Freeze base model layers if requested
        if self.freeze_base:
            for layer in base_model.layers:
                layer.trainable = False
            print(f"Froze {len(base_model.layers)} base layers")
        else:
            # Fine-tune only the last few layers
            for layer in base_model.layers[:-20]:
                layer.trainable = False
            print(f"Unfroze last 20 layers for fine-tuning")

        # Add custom top layers
        x = base_model.output
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(len(EXPRESSION_LABELS), activation='softmax')(x)

        # Create model
        model = Model(inputs=input_layer, outputs=outputs)

        # Compile model
        if self.freeze_base:
            # Higher learning rate for training from scratch top layers
            lr = 0.001
        else:
            # Lower learning rate for fine-tuning
            lr = 0.0001

        model.compile(
            loss='categorical_crossentropy',
            optimizer=Adam(learning_rate=lr),
            metrics=['accuracy']
        )

        return model

    def unfreeze_base_layers(self, num_layers=None):
        """
        Unfreeze base layers for fine-tuning.

        Args:
            num_layers: Number of layers to unfreeze from the end (None for all)
        """
        if self.model is None:
            raise ValueError("Model not initialized.")

        if num_layers is None:
            # Unfreeze all layers
            for layer in self.model.layers:
                layer.trainable = True
            print("Unfroze all layers")
        else:
            # Unfreeze last num_layers
            total_layers = len(self.model.layers)
            for i, layer in enumerate(self.model.layers):
                if i >= total_layers - num_layers:
                    layer.trainable = True
                else:
                    layer.trainable = False
            print(f"Unfroze last {num_layers} layers")

        # Recompile with lower learning rate for fine-tuning
        self.model.compile(
            loss='categorical_crossentropy',
            optimizer=Adam(learning_rate=0.00001),
            metrics=['accuracy']
        )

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
        # Convert to grayscale if image is colored (for non-pretrained models)
        if self.use_pretrained is None:
            if len(face_image.shape) == 3 and face_image.shape[2] > 1:
                gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            else:
                gray_face = face_image
        else:
            # For pre-trained models, keep as grayscale (will be converted to RGB in model)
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
