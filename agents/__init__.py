#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Multi-Agent System for Facial Emotion Recognition

This package implements a comprehensive agent-based architecture for facial emotion recognition,
featuring specialized agents for detection, classification, correction, and temporal smoothing.
"""

from .base_agent import BaseAgent, AgentMessage, AgentType
from .detection_agent import DetectionAgent, DNNDetectionAgent, HOGDetectionAgent, HaarDetectionAgent
from .classification_agent import ClassificationAgent, EnsembleClassificationAgent
from .correction_agent import CorrectionAgent, GlassesDetectionAgent, SmileDetectionAgent, BiasCorrectAgent
from .temporal_agent import TemporalAgent
from .orchestrator import OrchestratorAgent

__all__ = [
    'BaseAgent',
    'AgentMessage',
    'AgentType',
    'DetectionAgent',
    'DNNDetectionAgent',
    'HOGDetectionAgent',
    'HaarDetectionAgent',
    'ClassificationAgent',
    'EnsembleClassificationAgent',
    'CorrectionAgent',
    'GlassesDetectionAgent',
    'SmileDetectionAgent',
    'BiasCorrectAgent',
    'TemporalAgent',
    'OrchestratorAgent',
]

__version__ = '1.0.0'
