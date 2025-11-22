#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Advanced data augmentation utilities for facial expression recognition.
Includes advanced augmentation techniques to improve model robustness.
"""

import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator


class AdvancedAugmentation:
    """Advanced data augmentation for facial expression images."""

    def __init__(self,
                 rotation_range=25,
                 width_shift_range=0.15,
                 height_shift_range=0.15,
                 zoom_range=0.15,
                 shear_range=0.1,
                 horizontal_flip=True,
                 brightness_range=(0.8, 1.2),
                 contrast_range=(0.8, 1.2),
                 noise_factor=0.1):
        """
        Initialize advanced augmentation parameters.

        Args:
            rotation_range: Range for random rotations (degrees)
            width_shift_range: Fraction of width for horizontal shifts
            height_shift_range: Fraction of height for vertical shifts
            zoom_range: Range for random zoom
            shear_range: Shear intensity
            horizontal_flip: Whether to randomly flip images horizontally
            brightness_range: Range for brightness adjustment
            contrast_range: Range for contrast adjustment
            noise_factor: Amount of Gaussian noise to add
        """
        self.rotation_range = rotation_range
        self.width_shift_range = width_shift_range
        self.height_shift_range = height_shift_range
        self.zoom_range = zoom_range
        self.shear_range = shear_range
        self.horizontal_flip = horizontal_flip
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.noise_factor = noise_factor

    def get_keras_generator(self):
        """
        Get Keras ImageDataGenerator with configured augmentation parameters.

        Returns:
            ImageDataGenerator configured with augmentation parameters
        """
        return ImageDataGenerator(
            rotation_range=self.rotation_range,
            width_shift_range=self.width_shift_range,
            height_shift_range=self.height_shift_range,
            zoom_range=self.zoom_range,
            shear_range=self.shear_range,
            horizontal_flip=self.horizontal_flip,
            fill_mode='nearest',
            preprocessing_function=self._advanced_preprocessing
        )

    def _advanced_preprocessing(self, image):
        """
        Apply advanced preprocessing to an image.

        Args:
            image: Input image (normalized to [0, 1])

        Returns:
            Preprocessed image
        """
        # Random brightness adjustment
        if np.random.random() < 0.5:
            brightness_factor = np.random.uniform(*self.brightness_range)
            image = np.clip(image * brightness_factor, 0, 1)

        # Random contrast adjustment
        if np.random.random() < 0.5:
            contrast_factor = np.random.uniform(*self.contrast_range)
            mean = np.mean(image)
            image = np.clip((image - mean) * contrast_factor + mean, 0, 1)

        # Random Gaussian noise
        if np.random.random() < 0.5:
            noise = np.random.normal(0, self.noise_factor, image.shape)
            image = np.clip(image + noise, 0, 1)

        return image

    def apply_cutout(self, image, n_holes=1, hole_size=8):
        """
        Apply random cutout (random erasing) augmentation.

        Args:
            image: Input image array
            n_holes: Number of cutout regions
            hole_size: Size of each cutout region

        Returns:
            Image with cutout applied
        """
        h, w = image.shape[:2]
        mask = np.ones((h, w), np.float32)

        for _ in range(n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - hole_size // 2, 0, h)
            y2 = np.clip(y + hole_size // 2, 0, h)
            x1 = np.clip(x - hole_size // 2, 0, w)
            x2 = np.clip(x + hole_size // 2, 0, w)

            mask[y1:y2, x1:x2] = 0

        if len(image.shape) == 3:
            mask = mask[:, :, np.newaxis]

        return image * mask

    def apply_mixup(self, image1, image2, alpha=0.2):
        """
        Apply mixup augmentation between two images.

        Args:
            image1: First image
            image2: Second image
            alpha: Mixup interpolation coefficient

        Returns:
            Mixed image
        """
        lam = np.random.beta(alpha, alpha)
        return lam * image1 + (1 - lam) * image2

    def apply_elastic_transform(self, image, alpha=34, sigma=4):
        """
        Apply elastic transformation to the image.

        Args:
            image: Input image
            alpha: Scaling factor for displacement
            sigma: Standard deviation for Gaussian filter

        Returns:
            Elastically transformed image
        """
        shape = image.shape
        dx = cv2.GaussianBlur((np.random.rand(*shape[:2]) * 2 - 1), (0, 0), sigma) * alpha
        dy = cv2.GaussianBlur((np.random.rand(*shape[:2]) * 2 - 1), (0, 0), sigma) * alpha

        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

        if len(shape) == 3:
            transformed = np.zeros_like(image)
            for i in range(shape[2]):
                transformed[:, :, i] = cv2.remap(
                    image[:, :, i],
                    indices[1].astype(np.float32),
                    indices[0].astype(np.float32),
                    cv2.INTER_LINEAR
                )
            return transformed
        else:
            return cv2.remap(
                image,
                indices[1].astype(np.float32),
                indices[0].astype(np.float32),
                cv2.INTER_LINEAR
            )

    def apply_histogram_equalization(self, image):
        """
        Apply histogram equalization for better contrast.

        Args:
            image: Input image (assumed to be in [0, 1] range)

        Returns:
            Image with equalized histogram
        """
        # Convert to uint8
        img_uint8 = (image * 255).astype(np.uint8)

        if len(image.shape) == 3 and image.shape[2] > 1:
            # For color images, convert to YUV and equalize Y channel
            yuv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            img_uint8 = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        else:
            # For grayscale images
            if len(image.shape) == 3:
                img_uint8 = cv2.equalizeHist(img_uint8[:, :, 0])
                img_uint8 = img_uint8[:, :, np.newaxis]
            else:
                img_uint8 = cv2.equalizeHist(img_uint8)

        # Convert back to [0, 1]
        return img_uint8.astype(np.float32) / 255.0

    def apply_clahe(self, image, clip_limit=2.0, tile_grid_size=(8, 8)):
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Args:
            image: Input image (assumed to be in [0, 1] range)
            clip_limit: Threshold for contrast limiting
            tile_grid_size: Size of grid for histogram equalization

        Returns:
            Image with CLAHE applied
        """
        # Convert to uint8
        img_uint8 = (image * 255).astype(np.uint8)

        # Create CLAHE object
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

        if len(image.shape) == 3 and image.shape[2] > 1:
            # For color images, apply to each channel
            channels = cv2.split(img_uint8)
            channels = [clahe.apply(ch) for ch in channels]
            img_uint8 = cv2.merge(channels)
        else:
            # For grayscale images
            if len(image.shape) == 3:
                img_uint8 = clahe.apply(img_uint8[:, :, 0])
                img_uint8 = img_uint8[:, :, np.newaxis]
            else:
                img_uint8 = clahe.apply(img_uint8)

        # Convert back to [0, 1]
        return img_uint8.astype(np.float32) / 255.0


def create_augmentation_pipeline(augmentation_level='medium'):
    """
    Create an augmentation pipeline based on the specified level.

    Args:
        augmentation_level: 'light', 'medium', or 'heavy'

    Returns:
        AdvancedAugmentation instance configured for the specified level
    """
    if augmentation_level == 'light':
        return AdvancedAugmentation(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            shear_range=0.05,
            horizontal_flip=True,
            brightness_range=(0.9, 1.1),
            contrast_range=(0.9, 1.1),
            noise_factor=0.05
        )
    elif augmentation_level == 'medium':
        return AdvancedAugmentation(
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            zoom_range=0.15,
            shear_range=0.1,
            horizontal_flip=True,
            brightness_range=(0.85, 1.15),
            contrast_range=(0.85, 1.15),
            noise_factor=0.1
        )
    elif augmentation_level == 'heavy':
        return AdvancedAugmentation(
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            zoom_range=0.2,
            shear_range=0.15,
            horizontal_flip=True,
            brightness_range=(0.7, 1.3),
            contrast_range=(0.7, 1.3),
            noise_factor=0.15
        )
    else:
        raise ValueError(f"Unknown augmentation level: {augmentation_level}")


def augment_batch(images, labels, augmenter, apply_advanced=True):
    """
    Apply augmentation to a batch of images.

    Args:
        images: Batch of images (N, H, W, C)
        labels: Batch of labels
        augmenter: AdvancedAugmentation instance
        apply_advanced: Whether to apply advanced augmentations (cutout, elastic)

    Returns:
        Augmented images and labels
    """
    augmented_images = []

    for img in images:
        # Apply basic augmentations through preprocessing
        aug_img = augmenter._advanced_preprocessing(img)

        # Randomly apply advanced augmentations
        if apply_advanced:
            if np.random.random() < 0.3:
                aug_img = augmenter.apply_cutout(aug_img)

            if np.random.random() < 0.2:
                aug_img = augmenter.apply_elastic_transform(aug_img)

            if np.random.random() < 0.3:
                aug_img = augmenter.apply_clahe(aug_img)

        augmented_images.append(aug_img)

    return np.array(augmented_images), labels
