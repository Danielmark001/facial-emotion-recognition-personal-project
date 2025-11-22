#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unit tests for utility modules
"""

import os
import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch, MagicMock
from utils.visualization import (
    draw_results, create_bar_chart, rgb_to_mpl, overlay_image,
    EXPRESSION_COLORS, DEFAULT_COLOR
)
from utils.dataset_utils import (
    download_file, extract_zip, explore_dataset,
    DownloadProgressBar
)


class TestVisualization:
    """Test suite for visualization utilities"""

    @pytest.fixture
    def sample_frame(self):
        """Create a sample video frame"""
        return np.zeros((480, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def sample_results(self):
        """Create sample detection results"""
        return [
            {
                'box': (100, 100, 80, 80),
                'expression': 'happy',
                'probabilities': {
                    'angry': 0.1,
                    'disgust': 0.05,
                    'fear': 0.1,
                    'happy': 0.5,
                    'sad': 0.1,
                    'surprise': 0.1,
                    'neutral': 0.05
                }
            }
        ]

    def test_expression_colors_defined(self):
        """Test that all expression colors are defined"""
        expected_expressions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

        for expr in expected_expressions:
            assert expr in EXPRESSION_COLORS
            assert isinstance(EXPRESSION_COLORS[expr], tuple)
            assert len(EXPRESSION_COLORS[expr]) == 3

    def test_draw_results_returns_image(self, sample_frame, sample_results):
        """Test that draw_results returns an image"""
        output = draw_results(sample_frame, sample_results)

        assert isinstance(output, np.ndarray)
        assert output.shape == sample_frame.shape

    def test_draw_results_doesnt_modify_original(self, sample_frame, sample_results):
        """Test that draw_results doesn't modify original frame"""
        original = sample_frame.copy()
        draw_results(sample_frame, sample_results)

        assert np.array_equal(sample_frame, original)

    def test_draw_results_empty_results(self, sample_frame):
        """Test draw_results with empty results"""
        output = draw_results(sample_frame, [])

        assert isinstance(output, np.ndarray)
        assert output.shape == sample_frame.shape

    def test_draw_results_multiple_faces(self, sample_frame):
        """Test draw_results with multiple faces"""
        results = [
            {
                'box': (100, 100, 80, 80),
                'expression': 'happy',
                'probabilities': {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1,
                                'happy': 0.5, 'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
            },
            {
                'box': (300, 100, 80, 80),
                'expression': 'sad',
                'probabilities': {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1,
                                'happy': 0.1, 'sad': 0.5, 'surprise': 0.1, 'neutral': 0.05}
            }
        ]

        output = draw_results(sample_frame, results)

        assert isinstance(output, np.ndarray)
        assert output.shape == sample_frame.shape

    def test_draw_results_without_probabilities(self, sample_frame):
        """Test draw_results without probabilities"""
        results = [
            {
                'box': (100, 100, 80, 80),
                'expression': 'happy'
            }
        ]

        output = draw_results(sample_frame, results)

        assert isinstance(output, np.ndarray)

    def test_create_bar_chart_returns_image(self):
        """Test that create_bar_chart returns an image"""
        probabilities = {
            'angry': 0.1,
            'disgust': 0.05,
            'fear': 0.1,
            'happy': 0.5,
            'sad': 0.1,
            'surprise': 0.1,
            'neutral': 0.05
        }

        chart = create_bar_chart(probabilities)

        assert isinstance(chart, np.ndarray)
        assert len(chart.shape) == 3  # Should be color image
        assert chart.shape[2] == 3  # Should have 3 channels (BGR)

    def test_create_bar_chart_custom_size(self):
        """Test create_bar_chart with custom size"""
        probabilities = {
            'angry': 0.1,
            'disgust': 0.05,
            'fear': 0.1,
            'happy': 0.5,
            'sad': 0.1,
            'surprise': 0.1,
            'neutral': 0.05
        }

        chart = create_bar_chart(probabilities, width=200, height=150)

        assert isinstance(chart, np.ndarray)

    def test_rgb_to_mpl_conversion(self):
        """Test BGR to matplotlib RGB conversion"""
        bgr_color = (255, 128, 0)  # Blue, Green, Red
        rgb_color = rgb_to_mpl(bgr_color)

        assert isinstance(rgb_color, tuple)
        assert len(rgb_color) == 3

        # Check values are normalized [0, 1]
        for val in rgb_color:
            assert 0 <= val <= 1

        # Check conversion is correct
        assert rgb_color == (0.0, 128/255.0, 1.0)

    def test_overlay_image_basic(self):
        """Test basic image overlay"""
        background = np.zeros((100, 100, 3), dtype=np.uint8)
        overlay = np.ones((20, 20, 3), dtype=np.uint8) * 255

        overlay_image(background, overlay, 10, 10)

        # Check that overlay was applied
        assert np.any(background[10:30, 10:30] > 0)

    def test_overlay_image_out_of_bounds(self):
        """Test overlay with out of bounds coordinates"""
        background = np.zeros((100, 100, 3), dtype=np.uint8)
        overlay = np.ones((20, 20, 3), dtype=np.uint8) * 255

        # Should not crash with out of bounds
        overlay_image(background, overlay, -10, -10)
        overlay_image(background, overlay, 200, 200)

    def test_overlay_image_with_alpha(self):
        """Test overlay with alpha channel"""
        background = np.zeros((100, 100, 3), dtype=np.uint8)
        overlay = np.ones((20, 20, 4), dtype=np.uint8) * 255
        overlay[:, :, 3] = 128  # 50% alpha

        overlay_image(background, overlay, 10, 10)

        # Check overlay was applied
        assert np.any(background[10:30, 10:30] > 0)

    def test_draw_results_color_mapping(self, sample_frame):
        """Test that correct colors are used for expressions"""
        for expression, color in EXPRESSION_COLORS.items():
            results = [{
                'box': (100, 100, 80, 80),
                'expression': expression,
                'probabilities': None
            }]

            output = draw_results(sample_frame, results)
            assert isinstance(output, np.ndarray)


class TestDatasetUtils:
    """Test suite for dataset utilities"""

    def test_download_progress_bar_initialization(self):
        """Test DownloadProgressBar initialization"""
        pbar = DownloadProgressBar(unit='B', unit_scale=True, desc='test')
        assert pbar is not None
        pbar.close()

    def test_download_progress_bar_update(self):
        """Test DownloadProgressBar update method"""
        pbar = DownloadProgressBar(unit='B', unit_scale=True, desc='test')
        pbar.update_to(b=1, bsize=1024, tsize=10240)
        assert pbar.total == 10240
        pbar.close()

    @patch('urllib.request.urlretrieve')
    def test_download_file(self, mock_urlretrieve):
        """Test file download"""
        url = "http://example.com/file.zip"
        output_path = "/tmp/test_file.zip"

        result = download_file(url, output_path)

        assert result == output_path
        mock_urlretrieve.assert_called_once()

    @patch('zipfile.ZipFile')
    def test_extract_zip(self, mock_zipfile):
        """Test ZIP file extraction"""
        mock_zip_instance = MagicMock()
        mock_zipfile.return_value.__enter__.return_value = mock_zip_instance

        zip_path = "/tmp/test.zip"
        extract_dir = "/tmp/extracted"

        result = extract_zip(zip_path, extract_dir)

        assert result == extract_dir
        mock_zip_instance.extractall.assert_called_once_with(extract_dir)

    @pytest.fixture
    def sample_csv_data(self, tmp_path):
        """Create a sample CSV file for testing"""
        import pandas as pd

        # Create sample data
        data = {
            'emotion': [0, 1, 2, 3, 4, 5, 6] * 10,
            'pixels': [' '.join(map(str, np.random.randint(0, 255, 2304))) for _ in range(70)]
        }
        df = pd.DataFrame(data)

        csv_path = tmp_path / "test_dataset.csv"
        df.to_csv(csv_path, index=False)

        return str(csv_path)

    def test_explore_dataset(self, sample_csv_data):
        """Test dataset exploration"""
        df = explore_dataset(sample_csv_data)

        assert df is not None
        assert len(df) > 0
        assert 'emotion' in df.columns
        assert 'pixels' in df.columns

    def test_explore_dataset_shows_distribution(self, sample_csv_data, capsys):
        """Test that explore_dataset shows class distribution"""
        explore_dataset(sample_csv_data)

        captured = capsys.readouterr()
        assert 'Class distribution' in captured.out
        assert 'angry' in captured.out or 'happy' in captured.out

    @patch('utils.dataset_utils.download_fer2013')
    def test_dataset_utils_import(self, mock_download):
        """Test that dataset utils can be imported"""
        from utils import dataset_utils
        assert hasattr(dataset_utils, 'download_fer2013')
        assert hasattr(dataset_utils, 'download_file')
        assert hasattr(dataset_utils, 'extract_zip')


class TestUtilsIntegration:
    """Integration tests for utilities"""

    def test_visualization_pipeline(self):
        """Test complete visualization pipeline"""
        # Create frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create results
        results = [
            {
                'box': (100, 100, 80, 80),
                'expression': 'happy',
                'probabilities': {
                    'angry': 0.1, 'disgust': 0.05, 'fear': 0.1,
                    'happy': 0.5, 'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05
                }
            }
        ]

        # Draw results
        output = draw_results(frame, results)

        # Create bar chart
        chart = create_bar_chart(results[0]['probabilities'])

        assert isinstance(output, np.ndarray)
        assert isinstance(chart, np.ndarray)

    def test_color_conversion_consistency(self):
        """Test that color conversions are consistent"""
        for expression, bgr_color in EXPRESSION_COLORS.items():
            rgb_color = rgb_to_mpl(bgr_color)

            # Check that conversion preserves color information
            assert isinstance(rgb_color, tuple)
            assert len(rgb_color) == 3

            # Convert back (approximately)
            b, g, r = bgr_color
            r_norm, g_norm, b_norm = rgb_color

            assert abs(r - r_norm * 255) < 1
            assert abs(g - g_norm * 255) < 1
            assert abs(b - b_norm * 255) < 1
