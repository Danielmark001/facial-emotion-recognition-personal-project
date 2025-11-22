#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Multi-agent facial expression classification system.
Uses ensemble methods and voting mechanisms for improved accuracy.
"""

import numpy as np
from typing import List, Dict, Tuple
from models.expression_classifier import ExpressionClassifier, EXPRESSION_LABELS
from models.improved_classifier import ImprovedExpressionClassifier


class Agent:
    """Base agent class for emotion detection"""

    def __init__(self, name: str, classifier, weight: float = 1.0):
        """
        Initialize an agent.

        Args:
            name: Agent name/identifier
            classifier: Classifier instance
            weight: Agent weight in voting (higher = more influence)
        """
        self.name = name
        self.classifier = classifier
        self.weight = weight

    def predict(self, face_image) -> Tuple[str, Dict[str, float]]:
        """
        Predict emotion using this agent's classifier.

        Args:
            face_image: Input face image

        Returns:
            Tuple of (expression, probabilities)
        """
        return self.classifier.predict(face_image)


class MultiAgentClassifier:
    """Multi-agent emotion classification system"""

    def __init__(self, voting_method: str = "weighted_average"):
        """
        Initialize multi-agent classifier.

        Args:
            voting_method: Voting method ("majority", "weighted_average", "confidence_weighted")
        """
        self.agents: List[Agent] = []
        self.voting_method = voting_method

    def add_agent(self, name: str, classifier, weight: float = 1.0):
        """
        Add an agent to the ensemble.

        Args:
            name: Agent name
            classifier: Classifier instance
            weight: Agent weight
        """
        agent = Agent(name, classifier, weight)
        self.agents.append(agent)

    def remove_agent(self, name: str) -> bool:
        """
        Remove an agent from the ensemble.

        Args:
            name: Agent name to remove

        Returns:
            True if agent was removed, False otherwise
        """
        initial_length = len(self.agents)
        self.agents = [agent for agent in self.agents if agent.name != name]
        return len(self.agents) < initial_length

    def predict(self, face_image) -> Tuple[str, Dict[str, float], Dict[str, Dict]]:
        """
        Predict emotion using multi-agent voting.

        Args:
            face_image: Input face image

        Returns:
            Tuple of (final_expression, final_probabilities, agent_predictions)
        """
        if not self.agents:
            raise ValueError("No agents available. Add at least one agent.")

        # Collect predictions from all agents
        agent_predictions = {}
        for agent in self.agents:
            expression, probabilities = agent.predict(face_image)
            agent_predictions[agent.name] = {
                'expression': expression,
                'probabilities': probabilities,
                'weight': agent.weight
            }

        # Perform voting
        if self.voting_method == "majority":
            final_expression, final_probabilities = self._majority_voting(agent_predictions)
        elif self.voting_method == "weighted_average":
            final_expression, final_probabilities = self._weighted_average_voting(agent_predictions)
        elif self.voting_method == "confidence_weighted":
            final_expression, final_probabilities = self._confidence_weighted_voting(agent_predictions)
        else:
            raise ValueError(f"Unknown voting method: {self.voting_method}")

        return final_expression, final_probabilities, agent_predictions

    def _majority_voting(self, agent_predictions: Dict) -> Tuple[str, Dict[str, float]]:
        """
        Majority voting: most common prediction wins.

        Args:
            agent_predictions: Dictionary of agent predictions

        Returns:
            Tuple of (expression, probabilities)
        """
        # Count votes for each expression
        votes = {}
        for pred in agent_predictions.values():
            expression = pred['expression']
            weight = pred['weight']
            votes[expression] = votes.get(expression, 0) + weight

        # Get winner
        final_expression = max(votes, key=votes.get)

        # Average probabilities from agents that voted for winner
        final_probabilities = {label: 0.0 for label in EXPRESSION_LABELS}
        total_weight = 0

        for pred in agent_predictions.values():
            if pred['expression'] == final_expression:
                weight = pred['weight']
                total_weight += weight
                for label in EXPRESSION_LABELS:
                    final_probabilities[label] += pred['probabilities'][label] * weight

        # Normalize
        if total_weight > 0:
            for label in final_probabilities:
                final_probabilities[label] /= total_weight

        return final_expression, final_probabilities

    def _weighted_average_voting(self, agent_predictions: Dict) -> Tuple[str, Dict[str, float]]:
        """
        Weighted average voting: average probabilities weighted by agent weights.

        Args:
            agent_predictions: Dictionary of agent predictions

        Returns:
            Tuple of (expression, probabilities)
        """
        # Initialize aggregated probabilities
        final_probabilities = {label: 0.0 for label in EXPRESSION_LABELS}
        total_weight = 0

        # Aggregate weighted probabilities
        for pred in agent_predictions.values():
            weight = pred['weight']
            total_weight += weight
            for label in EXPRESSION_LABELS:
                final_probabilities[label] += pred['probabilities'][label] * weight

        # Normalize
        if total_weight > 0:
            for label in final_probabilities:
                final_probabilities[label] /= total_weight

        # Get final expression
        final_expression = max(final_probabilities, key=final_probabilities.get)

        return final_expression, final_probabilities

    def _confidence_weighted_voting(self, agent_predictions: Dict) -> Tuple[str, Dict[str, float]]:
        """
        Confidence-weighted voting: weight by prediction confidence.

        Args:
            agent_predictions: Dictionary of agent predictions

        Returns:
            Tuple of (expression, probabilities)
        """
        # Initialize aggregated probabilities
        final_probabilities = {label: 0.0 for label in EXPRESSION_LABELS}
        total_weight = 0

        # Aggregate confidence-weighted probabilities
        for pred in agent_predictions.values():
            # Use max probability as confidence
            confidence = max(pred['probabilities'].values())
            weight = pred['weight'] * confidence
            total_weight += weight

            for label in EXPRESSION_LABELS:
                final_probabilities[label] += pred['probabilities'][label] * weight

        # Normalize
        if total_weight > 0:
            for label in final_probabilities:
                final_probabilities[label] /= total_weight

        # Get final expression
        final_expression = max(final_probabilities, key=final_probabilities.get)

        return final_expression, final_probabilities

    def get_agent_count(self) -> int:
        """Get number of agents in the ensemble"""
        return len(self.agents)

    def get_agent_names(self) -> List[str]:
        """Get list of agent names"""
        return [agent.name for agent in self.agents]

    def set_voting_method(self, method: str):
        """
        Set the voting method.

        Args:
            method: Voting method name
        """
        valid_methods = ["majority", "weighted_average", "confidence_weighted"]
        if method not in valid_methods:
            raise ValueError(f"Invalid voting method. Choose from: {valid_methods}")
        self.voting_method = method
