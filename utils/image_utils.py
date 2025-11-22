#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Image processing utilities for facial expression recognition system.
"""

import cv2
import numpy as np
from .logger import get_logger

logger = get_logger(__name__)


def safe_roi_extract(image, x, y, w, h):
    """
    Safely extract a region of interest from an image with bounds checking.

    Args:
        image: Input image
        x: X-coordinate of top-left corner
        y: Y-coordinate of top-left corner
        w: Width of ROI
        h: Height of ROI

    Returns:
        Extracted ROI or None if extraction fails
    """
    if image is None or not isinstance(image, np.ndarray):
        logger.error("Invalid input image for ROI extraction")
        return None

    if image.size == 0:
        logger.error("Empty image for ROI extraction")
        return None

    img_h, img_w = image.shape[:2]

    # Clamp coordinates to image bounds
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))

    # Adjust width and height if they exceed image bounds
    w = min(w, img_w - x)
    h = min(h, img_h - y)

    # Ensure ROI has minimum size
    if w <= 0 or h <= 0:
        logger.warning(f"Invalid ROI dimensions: w={w}, h={h}")
        return None

    try:
        roi = image[y:y+h, x:x+w]

        # Validate extracted ROI
        if roi is None or roi.size == 0:
            logger.warning("Extracted ROI is empty")
            return None

        return roi

    except Exception as e:
        logger.error(f"Error extracting ROI: {e}", exc_info=True)
        return None


def validate_image(image, min_size=(10, 10)):
    """
    Validate that an image is suitable for processing.

    Args:
        image: Input image
        min_size: Minimum (width, height) required

    Returns:
        True if valid, False otherwise
    """
    if image is None:
        logger.error("Image is None")
        return False

    if not isinstance(image, np.ndarray):
        logger.error(f"Image must be numpy array, got {type(image)}")
        return False

    if image.size == 0:
        logger.error("Image is empty")
        return False

    if len(image.shape) not in [2, 3]:
        logger.error(f"Invalid image shape: {image.shape}")
        return False

    h, w = image.shape[:2]
    if w < min_size[0] or h < min_size[1]:
        logger.warning(f"Image too small: {w}x{h}, minimum required: {min_size[0]}x{min_size[1]}")
        return False

    return True


def safe_resize(image, target_size, interpolation=cv2.INTER_LINEAR):
    """
    Safely resize an image with error handling.

    Args:
        image: Input image
        target_size: Target (width, height)
        interpolation: Interpolation method

    Returns:
        Resized image or None if operation fails
    """
    if not validate_image(image):
        return None

    try:
        resized = cv2.resize(image, target_size, interpolation=interpolation)
        return resized
    except Exception as e:
        logger.error(f"Error resizing image: {e}", exc_info=True)
        return None


def safe_grayscale_convert(image):
    """
    Safely convert an image to grayscale.

    Args:
        image: Input image

    Returns:
        Grayscale image or None if conversion fails
    """
    if not validate_image(image):
        return None

    try:
        # Already grayscale
        if len(image.shape) == 2:
            return image

        # Convert based on number of channels
        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 1:
            return image[:, :, 0]
        else:
            logger.error(f"Unexpected number of channels: {image.shape[2]}")
            return None

    except Exception as e:
        logger.error(f"Error converting to grayscale: {e}", exc_info=True)
        return None
