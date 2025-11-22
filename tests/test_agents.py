#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unit tests for multi-agent emotion classification system
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock
from models.multi_agent_classifier import Agent, MultiAgentClassifier
from models.expression_classifier import EXPRESSION_LABELS


class TestAgent:
    """Test suite for Agent class"""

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

    @pytest.fixture
    def sample_face_image(self):
        """Create a sample face image"""
        return np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

    def test_agent_initialization(self, mock_classifier):
        """Test agent initialization"""
        agent = Agent("test_agent", mock_classifier, weight=1.5)

        assert agent.name == "test_agent"
        assert agent.classifier == mock_classifier
        assert agent.weight == 1.5

    def test_agent_default_weight(self, mock_classifier):
        """Test agent initialization with default weight"""
        agent = Agent("test_agent", mock_classifier)

        assert agent.weight == 1.0

    def test_agent_predict(self, mock_classifier, sample_face_image):
        """Test agent predict method"""
        agent = Agent("test_agent", mock_classifier)
        expression, probabilities = agent.predict(sample_face_image)

        assert expression == 'happy'
        assert isinstance(probabilities, dict)
        assert len(probabilities) == 7
        mock_classifier.predict.assert_called_once_with(sample_face_image)


class TestMultiAgentClassifier:
    """Test suite for MultiAgentClassifier class"""

    @pytest.fixture
    def mock_classifier_happy(self):
        """Create a mock classifier that predicts 'happy'"""
        classifier = Mock()
        classifier.predict.return_value = (
            'happy',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.5,
             'sad': 0.1, 'surprise': 0.1, 'neutral': 0.05}
        )
        return classifier

    @pytest.fixture
    def mock_classifier_sad(self):
        """Create a mock classifier that predicts 'sad'"""
        classifier = Mock()
        classifier.predict.return_value = (
            'sad',
            {'angry': 0.1, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.1,
             'sad': 0.45, 'surprise': 0.1, 'neutral': 0.1}
        )
        return classifier

    @pytest.fixture
    def mock_classifier_angry(self):
        """Create a mock classifier that predicts 'angry'"""
        classifier = Mock()
        classifier.predict.return_value = (
            'angry',
            {'angry': 0.6, 'disgust': 0.05, 'fear': 0.1, 'happy': 0.05,
             'sad': 0.1, 'surprise': 0.05, 'neutral': 0.05}
        )
        return classifier

    @pytest.fixture
    def sample_face_image(self):
        """Create a sample face image"""
        return np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)

    def test_initialization(self):
        """Test MultiAgentClassifier initialization"""
        mac = MultiAgentClassifier(voting_method="majority")

        assert mac.voting_method == "majority"
        assert len(mac.agents) == 0

    def test_add_agent(self, mock_classifier_happy):
        """Test adding an agent"""
        mac = MultiAgentClassifier()
        mac.add_agent("agent1", mock_classifier_happy, weight=1.0)

        assert len(mac.agents) == 1
        assert mac.agents[0].name == "agent1"
        assert mac.agents[0].weight == 1.0

    def test_add_multiple_agents(self, mock_classifier_happy, mock_classifier_sad):
        """Test adding multiple agents"""
        mac = MultiAgentClassifier()
        mac.add_agent("agent1", mock_classifier_happy)
        mac.add_agent("agent2", mock_classifier_sad)

        assert len(mac.agents) == 2
        assert mac.get_agent_count() == 2

    def test_remove_agent(self, mock_classifier_happy, mock_classifier_sad):
        """Test removing an agent"""
        mac = MultiAgentClassifier()
        mac.add_agent("agent1", mock_classifier_happy)
        mac.add_agent("agent2", mock_classifier_sad)

        result = mac.remove_agent("agent1")

        assert result is True
        assert len(mac.agents) == 1
        assert mac.agents[0].name == "agent2"

    def test_remove_nonexistent_agent(self, mock_classifier_happy):
        """Test removing a nonexistent agent"""
        mac = MultiAgentClassifier()
        mac.add_agent("agent1", mock_classifier_happy)

        result = mac.remove_agent("nonexistent")

        assert result is False
        assert len(mac.agents) == 1

    def test_get_agent_names(self, mock_classifier_happy, mock_classifier_sad):
        """Test getting agent names"""
        mac = MultiAgentClassifier()
        mac.add_agent("agent1", mock_classifier_happy)
        mac.add_agent("agent2", mock_classifier_sad)

        names = mac.get_agent_names()

        assert names == ["agent1", "agent2"]

    def test_predict_without_agents_raises_error(self, sample_face_image):
        """Test that predict without agents raises error"""
        mac = MultiAgentClassifier()

        with pytest.raises(ValueError, match="No agents available"):
            mac.predict(sample_face_image)

    def test_predict_majority_voting(self, mock_classifier_happy, mock_classifier_sad,
                                     mock_classifier_angry, sample_face_image):
        """Test prediction with majority voting"""
        mac = MultiAgentClassifier(voting_method="majority")
        mac.add_agent("agent1", mock_classifier_happy)
        mac.add_agent("agent2", mock_classifier_happy)
        mac.add_agent("agent3", mock_classifier_sad)

        expression, probabilities, agent_preds = mac.predict(sample_face_image)

        # Two agents vote for 'happy', one for 'sad'
        assert expression == 'happy'
        assert isinstance(probabilities, dict)
        assert len(agent_preds) == 3

    def test_predict_weighted_average_voting(self, mock_classifier_happy,
                                             mock_classifier_sad, sample_face_image):
        """Test prediction with weighted average voting"""
        mac = MultiAgentClassifier(voting_method="weighted_average")
        mac.add_agent("agent1", mock_classifier_happy, weight=1.0)
        mac.add_agent("agent2", mock_classifier_sad, weight=1.0)

        expression, probabilities, agent_preds = mac.predict(sample_face_image)

        assert isinstance(expression, str)
        assert expression in EXPRESSION_LABELS
        assert isinstance(probabilities, dict)

        # Check probabilities sum to ~1
        prob_sum = sum(probabilities.values())
        assert abs(prob_sum - 1.0) < 0.01

    def test_predict_confidence_weighted_voting(self, mock_classifier_happy,
                                                mock_classifier_sad, sample_face_image):
        """Test prediction with confidence-weighted voting"""
        mac = MultiAgentClassifier(voting_method="confidence_weighted")
        mac.add_agent("agent1", mock_classifier_happy, weight=1.0)
        mac.add_agent("agent2", mock_classifier_sad, weight=1.0)

        expression, probabilities, agent_preds = mac.predict(sample_face_image)

        assert isinstance(expression, str)
        assert isinstance(probabilities, dict)

    def test_weighted_voting_respects_weights(self, mock_classifier_happy,
                                              mock_classifier_sad, sample_face_image):
        """Test that voting respects agent weights"""
        mac = MultiAgentClassifier(voting_method="weighted_average")
        # Agent1 has much higher weight
        mac.add_agent("agent1", mock_classifier_happy, weight=10.0)
        mac.add_agent("agent2", mock_classifier_sad, weight=1.0)

        expression, probabilities, agent_preds = mac.predict(sample_face_image)

        # With high weight on 'happy' agent, should predict happy
        assert expression == 'happy'

    def test_agent_predictions_returned(self, mock_classifier_happy,
                                       mock_classifier_sad, sample_face_image):
        """Test that individual agent predictions are returned"""
        mac = MultiAgentClassifier()
        mac.add_agent("agent1", mock_classifier_happy)
        mac.add_agent("agent2", mock_classifier_sad)

        expression, probabilities, agent_preds = mac.predict(sample_face_image)

        assert "agent1" in agent_preds
        assert "agent2" in agent_preds
        assert agent_preds["agent1"]["expression"] == "happy"
        assert agent_preds["agent2"]["expression"] == "sad"

    def test_set_voting_method(self):
        """Test setting voting method"""
        mac = MultiAgentClassifier(voting_method="majority")
        mac.set_voting_method("weighted_average")

        assert mac.voting_method == "weighted_average"

    def test_set_invalid_voting_method(self):
        """Test setting invalid voting method"""
        mac = MultiAgentClassifier()

        with pytest.raises(ValueError, match="Invalid voting method"):
            mac.set_voting_method("invalid_method")

    def test_probabilities_sum_to_one(self, mock_classifier_happy,
                                     mock_classifier_sad, sample_face_image):
        """Test that final probabilities sum to approximately 1"""
        for method in ["majority", "weighted_average", "confidence_weighted"]:
            mac = MultiAgentClassifier(voting_method=method)
            mac.add_agent("agent1", mock_classifier_happy)
            mac.add_agent("agent2", mock_classifier_sad)

            _, probabilities, _ = mac.predict(sample_face_image)

            prob_sum = sum(probabilities.values())
            assert abs(prob_sum - 1.0) < 0.01, f"Failed for method {method}"

    def test_single_agent_prediction(self, mock_classifier_happy, sample_face_image):
        """Test prediction with single agent"""
        mac = MultiAgentClassifier()
        mac.add_agent("agent1", mock_classifier_happy)

        expression, probabilities, agent_preds = mac.predict(sample_face_image)

        # Should return same as single agent
        assert expression == "happy"
        assert len(agent_preds) == 1

    def test_all_voting_methods_work(self, mock_classifier_happy,
                                    mock_classifier_sad, sample_face_image):
        """Test that all voting methods produce valid results"""
        methods = ["majority", "weighted_average", "confidence_weighted"]

        for method in methods:
            mac = MultiAgentClassifier(voting_method=method)
            mac.add_agent("agent1", mock_classifier_happy)
            mac.add_agent("agent2", mock_classifier_sad)

            expression, probabilities, agent_preds = mac.predict(sample_face_image)

            assert expression in EXPRESSION_LABELS, f"Failed for method {method}"
            assert len(probabilities) == 7, f"Failed for method {method}"
            assert len(agent_preds) == 2, f"Failed for method {method}"
