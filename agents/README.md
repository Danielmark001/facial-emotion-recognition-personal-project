# Multi-Agent System for Facial Emotion Recognition

## Overview

This comprehensive multi-agent system implements an advanced architecture for facial emotion recognition. The system uses specialized agents that work together to detect faces, classify emotions, apply corrections, and smooth predictions over time.

## Architecture

### System Design

The multi-agent system follows a modular, hierarchical architecture:

```
┌─────────────────────────────────────────────────────────────┐
│                    Orchestrator Agent                        │
│              (Coordinates all agents)                        │
└────────────┬────────────┬─────────────┬────────────┬────────┘
             │            │             │            │
    ┌────────▼───┐  ┌────▼─────┐  ┌───▼──────┐  ┌─▼────────┐
    │ Detection  │  │Classification│ │Correction│ │ Temporal │
    │  Agents    │  │   Agents    │ │  Agents  │ │  Agent   │
    └────────────┘  └─────────────┘ └──────────┘ └──────────┘
         │                │              │             │
    ┌────┼────┬──────┐   │         ┌────┼────┬───┐   │
    │    │    │      │   │         │    │    │   │   │
   DNN  HOG  Haar  ...  Ensemble Glasses Smile Bias ...
                         Models
```

### Agent Types

#### 1. Base Agent (`base_agent.py`)

Abstract base class providing:
- Message passing infrastructure
- State management
- Threading support
- Logging capabilities
- Configuration management

**Key Features:**
- Priority queue for message handling
- Context manager support
- Error tracking and recovery
- Status reporting

#### 2. Detection Agents (`detection_agent.py`)

Specialized agents for face detection using different methods:

- **DNN Detection Agent**: Uses OpenCV's deep neural network face detector
  - High accuracy
  - Good performance on various face orientations
  - Configurable confidence threshold

- **HOG Detection Agent**: Uses dlib's Histogram of Oriented Gradients
  - Fast detection
  - Good for frontal faces
  - Falls back to Haar Cascade if dlib unavailable

- **Haar Detection Agent**: Uses OpenCV's Haar Cascade classifier
  - Lightweight and fast
  - Good for real-time applications
  - Configurable parameters (scale factor, min neighbors)

**Parallel Detection:**
Multiple detection agents can run in parallel, with results aggregated using:
- Union (with non-maximum suppression)
- Majority voting

#### 3. Classification Agents (`classification_agent.py`)

Agents for emotion classification:

- **Classification Agent**: Single CNN model classifier
  - Preprocesses face images
  - Predicts emotion probabilities
  - Returns confidence scores

- **Ensemble Classification Agent**: Multiple models with voting
  - **Hard Voting**: Majority vote on emotion labels
  - **Soft Voting**: Average probability distributions
  - Improved accuracy through ensemble methods

**Emotion Classes:**
- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

#### 4. Correction Agents (`correction_agent.py`)

Agents for bias mitigation and attribute detection:

- **Glasses Detection Agent**
  - Detects presence of glasses using:
    - Haar Cascade (if available)
    - Edge detection in upper face region
  - Adjusts confidence based on glasses presence

- **Smile Detection Agent**
  - Detects smiles using:
    - Haar Cascade for smile patterns
    - Brightness analysis in mouth region
  - Boosts "happy" emotion probability when smile detected

- **Bias Correction Agent**
  - Applies Bayesian correction using emotion priors
  - Mitigates common classification biases
  - Adjusts low-confidence predictions
  - Configurable emotion prior probabilities

#### 5. Temporal Agent (`temporal_agent.py`)

Smooths predictions across video frames:

**Smoothing Methods:**
- **Moving Average**: Simple average over window
- **Exponential Smoothing**: Weighted average favoring recent frames
- **Median Filtering**: Robust to outliers

**Features:**
- Maintains history per tracked face
- Configurable window size
- Automatic cleanup of old tracking data
- Face ID tracking support

#### 6. Orchestrator Agent (`orchestrator.py`)

Main coordination agent that manages the entire pipeline:

**Pipeline Stages:**
1. **Face Detection**
   - Runs detection agents (parallel if configured)
   - Aggregates results
   - Applies non-maximum suppression

2. **Emotion Classification**
   - Extracts face regions
   - Runs classification agents
   - Performs ensemble voting if enabled

3. **Correction**
   - Applies glasses detection
   - Applies smile detection
   - Applies bias correction

4. **Temporal Smoothing** (optional)
   - Smooths predictions over time
   - Maintains tracking history

**Features:**
- Configurable pipeline stages
- Parallel execution where possible
- Comprehensive error handling
- Performance monitoring
- Agent status reporting

## Configuration

Configuration is managed through `config.yaml`:

### Key Configuration Options

```yaml
orchestrator:
  use_parallel_detection: true    # Enable parallel face detection
  detection_voting: "union"       # Aggregation method
  use_temporal: true              # Enable temporal smoothing

detection:
  use_dnn: true                   # Enable DNN detector
  use_hog: false                  # Enable HOG detector
  use_haar: false                 # Enable Haar detector

classification:
  use_ensemble: true              # Use ensemble of models
  voting_method: "soft"           # "soft" or "hard" voting

correction:
  use_glasses_detection: true     # Enable glasses detection
  use_smile_detection: true       # Enable smile detection
  use_bias_correction: true       # Enable bias correction

temporal:
  window_size: 5                  # Frames to average
  smoothing_method: "moving_average"  # Smoothing algorithm
```

## Usage

### Basic Usage

```python
from agents import OrchestratorAgent
import cv2
import yaml

# Load configuration
with open('agents/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Initialize orchestrator
orchestrator = OrchestratorAgent(config=config)

# Process an image
image = cv2.imread('test_image.jpg')
results = orchestrator.process({'image': image})

# Access results
print(f"Faces detected: {results['faces_detected']}")
for i, prediction in enumerate(results['predictions']):
    print(f"Face {i+1}: {prediction['emotion']} ({prediction['confidence']:.2%})")
```

### Running the Demo

#### Image Mode
```bash
python multi_agent_demo.py --mode image --input path/to/image.jpg
```

#### Webcam Mode
```bash
python multi_agent_demo.py --mode webcam --camera 0
```

#### Video Mode
```bash
python multi_agent_demo.py --mode video --input path/to/video.mp4
```

#### Custom Configuration
```bash
python multi_agent_demo.py --mode webcam --config custom_config.yaml
```

### Advanced Usage

#### Individual Agent Usage

```python
from agents import DNNDetectionAgent, ClassificationAgent

# Face detection
detector = DNNDetectionAgent(config={'confidence_threshold': 0.5})
detection_result = detector.process({'image': image})

# Emotion classification
classifier = ClassificationAgent(config={'model_path': 'models/expression_model.h5'})
classification_result = classifier.process({'faces': face_images})
```

#### Message Passing

```python
# Agents support asynchronous message passing
detector.start()  # Start in background thread

# Send message
message = detector.send_message(
    receiver='classifier',
    msg_type='process',
    data={'image': image}
)

# Stop agent
detector.stop()
```

#### Context Manager

```python
# Agents support context manager protocol
with DNNDetectionAgent() as detector:
    result = detector.process({'image': image})
# Agent automatically stopped
```

## File Structure

```
agents/
├── __init__.py              # Package initialization and exports
├── base_agent.py            # Base agent class and message infrastructure
├── detection_agent.py       # Face detection agents (DNN, HOG, Haar)
├── classification_agent.py  # Emotion classification agents
├── correction_agent.py      # Correction agents (glasses, smile, bias)
├── temporal_agent.py        # Temporal smoothing agent
├── orchestrator.py          # Main orchestrator agent
├── config.yaml              # Configuration file
└── README.md                # This file
```

## Key Features

### 1. Modularity
- Each agent is independent and reusable
- Easy to add new agents or modify existing ones
- Clear separation of concerns

### 2. Parallel Processing
- Multiple detection agents run in parallel
- Thread-safe message passing
- Efficient resource utilization

### 3. Ensemble Methods
- Multiple detection methods for robustness
- Ensemble classification for improved accuracy
- Configurable voting strategies

### 4. Bias Mitigation
- Glasses detection adjusts for obscured features
- Smile detection improves happy emotion accuracy
- Bayesian bias correction for low-confidence predictions

### 5. Temporal Consistency
- Smooth predictions across video frames
- Multiple smoothing algorithms
- Per-face tracking

### 6. Extensibility
- Easy to add new agent types
- Configuration-driven architecture
- Plugin-style design

## Performance Considerations

### Optimization Tips

1. **Detection Method Selection**
   - Use DNN for accuracy
   - Use Haar for speed
   - Use ensemble for robustness

2. **Parallel Processing**
   - Enable parallel detection for multi-core systems
   - Adjust max_parallel_workers in config

3. **Temporal Smoothing**
   - Larger window_size = smoother but slower response
   - Exponential smoothing for balance
   - Median filtering for noisy environments

4. **Model Selection**
   - Single model for speed
   - Ensemble for accuracy
   - Adjust voting method based on needs

### Typical Performance

- **Single Image**: 50-200ms (depending on image size and configuration)
- **Video Stream**: 10-30 FPS (depending on resolution and hardware)
- **Detection**: 10-50ms per image
- **Classification**: 20-100ms per face
- **Correction**: 5-20ms per face
- **Temporal**: 1-5ms per face

## Error Handling

The system includes comprehensive error handling:

- Agent-level error tracking
- Graceful degradation (e.g., HOG fallback to Haar)
- Detailed logging
- Status reporting

```python
# Check agent status
status = orchestrator.get_agent_status()
print(f"Error count: {status['orchestrator']['state']['error_count']}")

# Reset agents if needed
orchestrator.reset()
```

## Future Enhancements

Potential improvements to the multi-agent system:

1. **Additional Detection Methods**
   - MTCNN detector
   - RetinaFace detector
   - Face landmark detection

2. **Enhanced Classification**
   - Attention mechanisms
   - Multi-task learning (emotion + attributes)
   - Transfer learning support

3. **Advanced Corrections**
   - Age/gender bias correction
   - Lighting correction
   - Pose normalization

4. **Distributed Processing**
   - Multi-machine deployment
   - GPU acceleration
   - Model serving (TensorFlow Serving, TorchServe)

5. **Monitoring & Analytics**
   - Real-time performance metrics
   - Agent health monitoring
   - A/B testing framework

## Contributing

When adding new agents:

1. Inherit from `BaseAgent`
2. Implement the `process()` method
3. Add to `__init__.py` exports
4. Update configuration schema
5. Add tests
6. Update documentation

## License

See main project LICENSE file.

## References

- OpenCV DNN Face Detector: https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector
- dlib HOG Detector: http://dlib.net/
- Ensemble Methods: https://scikit-learn.org/stable/modules/ensemble.html
- Temporal Smoothing: https://en.wikipedia.org/wiki/Exponential_smoothing
