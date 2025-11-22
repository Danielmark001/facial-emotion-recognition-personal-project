# Test Suite Documentation

Comprehensive testing infrastructure for the Facial Expression Recognition system.

## Overview

This test suite provides comprehensive coverage for:
- Face detection modules
- Emotion classification models
- Multi-agent ensemble system
- Utility functions
- Integration tests
- Performance benchmarks

## Test Structure

```
tests/
├── __init__.py              # Test package initialization
├── conftest.py              # Shared pytest fixtures
├── fixtures/                # Test data and fixtures
│   └── __init__.py
├── test_face_detector.py    # Face detection tests
├── test_classifiers.py      # Emotion classifier tests
├── test_agents.py           # Multi-agent system tests
├── test_utils.py            # Utility function tests
├── test_integration.py      # End-to-end integration tests
└── test_performance.py      # Performance benchmarks
```

## Installation

Install testing dependencies:

```bash
pip install -r test_requirements.txt
```

## Running Tests

### Run all tests
```bash
pytest
```

### Run specific test file
```bash
pytest tests/test_face_detector.py
```

### Run specific test class
```bash
pytest tests/test_face_detector.py::TestFaceDetector
```

### Run specific test
```bash
pytest tests/test_face_detector.py::TestFaceDetector::test_init_dnn_method
```

### Run with verbose output
```bash
pytest -v
```

### Run with coverage report
```bash
pytest --cov=models --cov=utils --cov-report=html --cov-report=term-missing
```

### Run only unit tests (skip slow tests)
```bash
pytest -m "not slow"
```

### Run only integration tests
```bash
pytest -m integration
```

### Run only performance benchmarks
```bash
pytest -m performance
```

### Run performance benchmarks only
```bash
pytest tests/test_performance.py --benchmark-only
```

### Run tests in parallel
```bash
pytest -n auto
```

## Test Categories

### Unit Tests
Test individual components in isolation:
- `test_face_detector.py` - Face detection methods
- `test_classifiers.py` - Emotion classification models
- `test_agents.py` - Multi-agent system
- `test_utils.py` - Utility functions

### Integration Tests
Test component interactions:
- `test_integration.py` - End-to-end pipeline tests

### Performance Tests
Benchmark system performance:
- `test_performance.py` - FPS, latency, throughput benchmarks

## Coverage Reports

### Generate HTML coverage report
```bash
pytest --cov=models --cov=utils --cov-report=html
```

View report: `open htmlcov/index.html`

### Generate terminal coverage report
```bash
pytest --cov=models --cov=utils --cov-report=term-missing
```

### Generate XML coverage report (for CI/CD)
```bash
pytest --cov=models --cov=utils --cov-report=xml
```

## Continuous Integration

Tests run automatically on:
- Push to main/develop branches
- Pull requests
- Manual workflow dispatch

See `.github/workflows/tests.yml` for CI/CD configuration.

### CI/CD Jobs
1. **Test** - Runs on multiple OS and Python versions
2. **Performance** - Runs performance benchmarks
3. **Lint** - Code quality checks
4. **Security** - Security vulnerability scanning

## Writing New Tests

### Test Naming Convention
- Test files: `test_<module_name>.py`
- Test classes: `Test<ClassName>`
- Test functions: `test_<feature_description>`

### Example Test
```python
import pytest
from models.expression_classifier import ExpressionClassifier

class TestExpressionClassifier:
    @pytest.fixture
    def classifier(self):
        """Create a classifier instance for testing"""
        return ExpressionClassifier()

    def test_predict_returns_emotion(self, classifier):
        """Test that predict returns valid emotion"""
        face_image = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        expression, probabilities = classifier.predict(face_image)

        assert expression in EXPRESSION_LABELS
        assert isinstance(probabilities, dict)
```

### Using Fixtures
Fixtures are defined in `conftest.py` and available to all tests:
- `sample_image` - Random test image
- `sample_face_roi` - Face region of interest
- `sample_grayscale_face` - Grayscale face image
- `mock_probabilities` - Sample probability distribution

### Mocking External Dependencies
```python
from unittest.mock import Mock, patch

def test_with_mock():
    mock_model = Mock()
    mock_model.predict.return_value = ('happy', {...})

    classifier = ExpressionClassifier()
    classifier.model = mock_model

    result = classifier.predict(face_image)
    assert result is not None
```

## Test Markers

Use markers to categorize tests:

```python
@pytest.mark.slow
def test_long_running_operation():
    """Test that takes a long time"""
    pass

@pytest.mark.integration
def test_full_pipeline():
    """Integration test"""
    pass

@pytest.mark.performance
def test_benchmark():
    """Performance benchmark"""
    pass
```

## Debugging Tests

### Run with print statements visible
```bash
pytest -s
```

### Stop on first failure
```bash
pytest -x
```

### Drop into debugger on failure
```bash
pytest --pdb
```

### Run last failed tests only
```bash
pytest --lf
```

## Performance Benchmarking

### Run benchmarks
```bash
pytest tests/test_performance.py --benchmark-only
```

### Save benchmark results
```bash
pytest tests/test_performance.py --benchmark-autosave
```

### Compare benchmarks
```bash
pytest tests/test_performance.py --benchmark-compare
```

## Best Practices

1. **Test Independence** - Tests should not depend on each other
2. **Use Fixtures** - Reuse common test setup code
3. **Mock External Dependencies** - Avoid network calls, file I/O in unit tests
4. **Descriptive Names** - Test names should describe what they test
5. **Fast Tests** - Keep unit tests fast; mark slow tests appropriately
6. **Assertions** - Include clear assertion messages
7. **Coverage** - Aim for >80% code coverage
8. **Documentation** - Document complex test scenarios

## Troubleshooting

### Tests fail with import errors
```bash
pip install -r requirements.txt -r test_requirements.txt
```

### Coverage report not generated
```bash
pip install pytest-cov
pytest --cov=models --cov=utils
```

### Performance tests timeout
```bash
pytest tests/test_performance.py --timeout=600
```

### Tests pass locally but fail in CI
- Check Python version compatibility
- Ensure all dependencies are in requirements.txt
- Check for platform-specific issues

## Resources

- [pytest Documentation](https://docs.pytest.org/)
- [pytest-cov Documentation](https://pytest-cov.readthedocs.io/)
- [pytest-benchmark Documentation](https://pytest-benchmark.readthedocs.io/)
- [Python unittest.mock](https://docs.python.org/3/library/unittest.mock.html)
