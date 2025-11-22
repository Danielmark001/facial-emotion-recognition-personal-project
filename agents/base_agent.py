#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Base Agent class for the multi-agent facial emotion recognition system.

This module defines the abstract base class and message passing infrastructure
for all agents in the system.
"""

from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time
import threading
import queue
import logging


# Configure logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')


class AgentType(Enum):
    """Enumeration of agent types in the system."""
    DETECTION = "detection"
    CLASSIFICATION = "classification"
    CORRECTION = "correction"
    TEMPORAL = "temporal"
    ORCHESTRATOR = "orchestrator"


@dataclass
class AgentMessage:
    """Message structure for inter-agent communication."""
    sender: str
    receiver: str
    msg_type: str
    data: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    priority: int = 0  # Higher values = higher priority

    def __lt__(self, other):
        """Compare messages by priority for priority queue."""
        return self.priority > other.priority  # Higher priority first


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the multi-agent system.

    This class provides:
    - Message passing infrastructure
    - State management
    - Parallel processing support
    - Logging capabilities
    """

    def __init__(self, agent_id: str, agent_type: AgentType, config: Optional[Dict] = None):
        """
        Initialize the base agent.

        Args:
            agent_id: Unique identifier for this agent
            agent_type: Type of agent from AgentType enum
            config: Configuration dictionary for the agent
        """
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.config = config or {}

        # Message queue for incoming messages
        self.message_queue = queue.PriorityQueue()

        # State management
        self.state = {
            'status': 'initialized',
            'last_action': None,
            'message_count': 0,
            'error_count': 0,
        }

        # Threading support
        self.is_running = False
        self.thread = None

        # Logger
        self.logger = logging.getLogger(f"{self.__class__.__name__}[{agent_id}]")
        self.logger.info(f"Agent initialized with type: {agent_type.value}")

    @abstractmethod
    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process data and return results.

        This is the main processing method that each agent must implement.

        Args:
            data: Input data dictionary

        Returns:
            Dictionary containing processing results
        """
        pass

    def send_message(self, receiver: str, msg_type: str, data: Dict[str, Any], priority: int = 0):
        """
        Send a message to another agent.

        Args:
            receiver: ID of the receiving agent
            msg_type: Type of message
            data: Message data
            priority: Message priority (higher = more important)
        """
        message = AgentMessage(
            sender=self.agent_id,
            receiver=receiver,
            msg_type=msg_type,
            data=data,
            priority=priority
        )
        self.logger.debug(f"Sending message to {receiver}: {msg_type}")
        return message

    def receive_message(self, message: AgentMessage):
        """
        Receive a message from another agent.

        Args:
            message: AgentMessage object
        """
        self.message_queue.put(message)
        self.state['message_count'] += 1
        self.logger.debug(f"Received message from {message.sender}: {message.msg_type}")

    def get_message(self, timeout: Optional[float] = None) -> Optional[AgentMessage]:
        """
        Get the next message from the queue.

        Args:
            timeout: Timeout in seconds (None = blocking, 0 = non-blocking)

        Returns:
            AgentMessage or None if queue is empty
        """
        try:
            if timeout == 0:
                return self.message_queue.get_nowait()
            else:
                return self.message_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def process_message(self, message: AgentMessage) -> Optional[Dict[str, Any]]:
        """
        Process a received message.

        Args:
            message: AgentMessage to process

        Returns:
            Processing result or None
        """
        self.logger.debug(f"Processing message: {message.msg_type}")

        try:
            if message.msg_type == 'process':
                return self.process(message.data)
            elif message.msg_type == 'status':
                return self.get_status()
            elif message.msg_type == 'configure':
                self.configure(message.data)
                return {'status': 'configured'}
            else:
                self.logger.warning(f"Unknown message type: {message.msg_type}")
                return None
        except Exception as e:
            self.state['error_count'] += 1
            self.logger.error(f"Error processing message: {e}")
            return {'error': str(e)}

    def configure(self, config: Dict[str, Any]):
        """
        Update agent configuration.

        Args:
            config: New configuration dictionary
        """
        self.config.update(config)
        self.logger.info(f"Configuration updated: {config}")

    def get_status(self) -> Dict[str, Any]:
        """
        Get current agent status.

        Returns:
            Dictionary containing agent status information
        """
        return {
            'agent_id': self.agent_id,
            'agent_type': self.agent_type.value,
            'state': self.state.copy(),
            'config': self.config.copy(),
            'queue_size': self.message_queue.qsize(),
        }

    def start(self):
        """Start the agent in a separate thread."""
        if self.is_running:
            self.logger.warning("Agent is already running")
            return

        self.is_running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        self.logger.info("Agent started in background thread")

    def stop(self):
        """Stop the agent thread."""
        if not self.is_running:
            self.logger.warning("Agent is not running")
            return

        self.is_running = False
        if self.thread:
            self.thread.join(timeout=5.0)
        self.logger.info("Agent stopped")

    def _run_loop(self):
        """Main processing loop for threaded operation."""
        self.state['status'] = 'running'

        while self.is_running:
            try:
                # Get message with timeout to allow checking is_running
                message = self.get_message(timeout=0.1)

                if message:
                    self.process_message(message)

            except Exception as e:
                self.logger.error(f"Error in run loop: {e}")
                self.state['error_count'] += 1

        self.state['status'] = 'stopped'

    def reset(self):
        """Reset agent state."""
        self.state = {
            'status': 'initialized',
            'last_action': None,
            'message_count': 0,
            'error_count': 0,
        }

        # Clear message queue
        while not self.message_queue.empty():
            try:
                self.message_queue.get_nowait()
            except queue.Empty:
                break

        self.logger.info("Agent state reset")

    def __repr__(self):
        """String representation of the agent."""
        return f"{self.__class__.__name__}(id={self.agent_id}, type={self.agent_type.value})"

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
