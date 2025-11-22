#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Logging utility for facial expression recognition system.
Provides centralized logging with file and console output.
"""

import os
import logging
import sys
from datetime import datetime


def setup_logger(name='facial_expression_recognition',
                log_dir='logs',
                log_level=logging.INFO,
                console_output=True,
                file_output=True):
    """
    Set up a logger with file and console handlers.

    Args:
        name: Name of the logger
        log_dir: Directory to store log files
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        console_output: Whether to output to console
        file_output: Whether to output to file

    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    # Remove existing handlers to avoid duplicates
    logger.handlers = []

    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    simple_formatter = logging.Formatter(
        '%(levelname)s - %(message)s'
    )

    # Add console handler if requested
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(simple_formatter)
        logger.addHandler(console_handler)

    # Add file handler if requested
    if file_output:
        try:
            # Create log directory if it doesn't exist
            os.makedirs(log_dir, exist_ok=True)

            # Create log file with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')

            file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
            file_handler.setLevel(log_level)
            file_handler.setFormatter(detailed_formatter)
            logger.addHandler(file_handler)

            logger.info(f"Logging to file: {log_file}")
        except Exception as e:
            logger.warning(f"Could not create file handler: {e}")

    return logger


def get_logger(name='facial_expression_recognition'):
    """
    Get an existing logger or create a new one.

    Args:
        name: Name of the logger

    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)

    # If logger has no handlers, set it up
    if not logger.handlers:
        logger = setup_logger(name)

    return logger


class LoggerMixin:
    """
    Mixin class to add logging capabilities to any class.
    Usage: class MyClass(LoggerMixin): ...
    """

    @property
    def logger(self):
        """Get logger for this class."""
        if not hasattr(self, '_logger'):
            logger_name = f"{self.__class__.__module__}.{self.__class__.__name__}"
            self._logger = get_logger(logger_name)
        return self._logger


def log_exception(logger, exception, message="An error occurred"):
    """
    Log an exception with full traceback.

    Args:
        logger: Logger instance
        exception: Exception object
        message: Additional context message
    """
    logger.error(f"{message}: {str(exception)}", exc_info=True)


def log_function_call(func):
    """
    Decorator to log function calls with arguments and return values.

    Usage:
        @log_function_call
        def my_function(arg1, arg2):
            ...
    """
    def wrapper(*args, **kwargs):
        logger = get_logger()
        func_name = func.__name__
        logger.debug(f"Calling {func_name} with args={args}, kwargs={kwargs}")
        try:
            result = func(*args, **kwargs)
            logger.debug(f"{func_name} returned successfully")
            return result
        except Exception as e:
            logger.error(f"{func_name} raised exception: {e}", exc_info=True)
            raise
    return wrapper


# Create a default logger instance
default_logger = setup_logger()


if __name__ == "__main__":
    # Test the logger
    logger = setup_logger('test_logger', log_level=logging.DEBUG)

    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.critical("This is a critical message")

    # Test exception logging
    try:
        raise ValueError("Test exception")
    except Exception as e:
        log_exception(logger, e, "Testing exception logging")

    print("Logger test completed. Check the logs directory.")
