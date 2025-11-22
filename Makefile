# Makefile for Facial Expression Recognition Project

.PHONY: help install install-dev test test-unit test-integration test-performance test-all coverage lint format clean

help:
	@echo "Available commands:"
	@echo "  make install          - Install production dependencies"
	@echo "  make install-dev      - Install development and testing dependencies"
	@echo "  make test             - Run all tests"
	@echo "  make test-unit        - Run unit tests only"
	@echo "  make test-integration - Run integration tests only"
	@echo "  make test-performance - Run performance benchmarks"
	@echo "  make coverage         - Generate coverage report"
	@echo "  make lint             - Run linters"
	@echo "  make format           - Format code with black"
	@echo "  make clean            - Remove generated files"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install -r test_requirements.txt

test:
	pytest -v

test-unit:
	pytest tests/test_face_detector.py tests/test_classifiers.py tests/test_agents.py tests/test_utils.py -v

test-integration:
	pytest tests/test_integration.py -v

test-performance:
	pytest tests/test_performance.py --benchmark-only -v

test-all:
	pytest tests/ -v --tb=short

coverage:
	pytest --cov=models --cov=utils --cov-report=html --cov-report=term-missing
	@echo "Coverage report generated in htmlcov/index.html"

coverage-xml:
	pytest --cov=models --cov=utils --cov-report=xml

lint:
	flake8 models/ utils/ tests/ --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 models/ utils/ tests/ --count --exit-zero --max-complexity=10 --max-line-length=100 --statistics

format:
	black models/ utils/ tests/

format-check:
	black --check --diff models/ utils/ tests/

clean:
	find . -type f -name '*.pyc' -delete
	find . -type d -name '__pycache__' -delete
	find . -type d -name '*.egg-info' -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov
	rm -rf coverage.xml
	rm -rf .benchmarks
	rm -rf build
	rm -rf dist

# Development workflow
dev-setup: install-dev
	@echo "Development environment ready!"

# Quick test during development
quick-test:
	pytest tests/ -x -v --tb=short

# Run tests with coverage
test-cov:
	pytest --cov=models --cov=utils --cov-report=term-missing -v
