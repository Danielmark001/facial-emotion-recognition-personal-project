# Quick Start Guide: Multi-Agent System

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

Required packages:
- numpy
- opencv-python
- tensorflow
- pyyaml
- (optional) dlib - for HOG detection

2. **Verify installation:**
```bash
python3 -c "import cv2, numpy, tensorflow, yaml; print('All dependencies installed!')"
```

## Basic Usage

### 1. Running the Demo

#### Webcam Demo (Recommended for first try)
```bash
python multi_agent_demo.py --mode webcam
```

Controls:
- `q` - Quit
- `s` - Save screenshot

#### Image Demo
```bash
python multi_agent_demo.py --mode image --input path/to/image.jpg
```

#### Video Demo
```bash
python multi_agent_demo.py --mode video --input path/to/video.mp4
```

Controls:
- `q` - Quit
- `p` - Pause/Resume

### 2. Python API Usage

#### Simple Example
```python
from agents import OrchestratorAgent
import cv2
import yaml

# Load configuration
with open('agents/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Create orchestrator
orchestrator = OrchestratorAgent(config=config)

# Process image
image = cv2.imread('test.jpg')
results = orchestrator.process({'image': image})

# Print results
print(f"Faces: {results['faces_detected']}")
for i, pred in enumerate(results['predictions']):
    print(f"Face {i}: {pred['emotion']} ({pred['confidence']:.1%})")
```

#### Video Processing Example
```python
import cv2
import yaml
from agents import OrchestratorAgent

# Setup
config = yaml.safe_load(open('agents/config.yaml'))
orchestrator = OrchestratorAgent(config=config)
cap = cv2.VideoCapture(0)  # or video file path

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Process frame
    results = orchestrator.process({'image': frame})

    # Use results
    for box, pred in zip(results['face_boxes'], results['predictions']):
        x, y, w, h = box
        emotion = pred['emotion']
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Result', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## Configuration

### Default Configuration

The system uses `agents/config.yaml` by default. Key settings:

```yaml
orchestrator:
  use_parallel_detection: true    # Enable parallel detection
  use_temporal: true              # Enable temporal smoothing

detection:
  use_dnn: true                   # DNN face detector

classification:
  use_ensemble: true              # Use ensemble voting
  voting_method: "soft"           # Probability averaging

correction:
  use_glasses_detection: true
  use_smile_detection: true
  use_bias_correction: true

temporal:
  window_size: 5                  # Frames to smooth
  smoothing_method: "moving_average"
```

### Custom Configuration

Create your own config file:

```yaml
# my_config.yaml
orchestrator:
  use_parallel_detection: false   # Faster for single core
  use_temporal: false             # Disable for images

detection:
  use_dnn: true
  dnn:
    confidence_threshold: 0.7     # Higher threshold

classification:
  use_ensemble: false             # Single model
  single:
    model_path: "models/expression_model.h5"
```

Use it:
```bash
python multi_agent_demo.py --mode webcam --config my_config.yaml
```

## Individual Agent Usage

### Detection Only
```python
from agents import DNNDetectionAgent

detector = DNNDetectionAgent(config={'confidence_threshold': 0.5})
result = detector.process({'image': image})

faces = result['faces']  # List of (x, y, w, h) tuples
```

### Classification Only
```python
from agents import ClassificationAgent

classifier = ClassificationAgent(
    config={'model_path': 'models/expression_model.h5'}
)
result = classifier.process({'faces': face_images})

predictions = result['predictions']
for pred in predictions:
    print(f"{pred['emotion']}: {pred['confidence']:.2%}")
```

### Ensemble Classification
```python
from agents import EnsembleClassificationAgent

ensemble = EnsembleClassificationAgent(config={
    'model_paths': [
        'models/model1.h5',
        'models/model2.h5',
        'models/model3.h5'
    ],
    'voting_method': 'soft'
})

result = ensemble.process({'faces': face_images})
```

### Temporal Smoothing
```python
from agents import TemporalAgent

temporal = TemporalAgent(config={
    'window_size': 10,
    'smoothing_method': 'exponential',
    'alpha': 0.3
})

# For each frame:
result = temporal.process({
    'predictions': current_predictions,
    'face_ids': [0, 1, 2]  # Track multiple faces
})

smoothed = result['predictions']
```

## Common Configurations

### For Maximum Accuracy
```yaml
orchestrator:
  use_parallel_detection: true
  detection_voting: "union"
  use_temporal: true

detection:
  use_dnn: true
  use_hog: true
  dnn:
    confidence_threshold: 0.7

classification:
  use_ensemble: true
  voting_method: "soft"

temporal:
  window_size: 10
  smoothing_method: "median"
```

### For Maximum Speed
```yaml
orchestrator:
  use_parallel_detection: false
  use_temporal: false

detection:
  use_haar: true
  haar:
    scale_factor: 1.2
    min_neighbors: 3

classification:
  use_ensemble: false
  single:
    model_path: "models/expression_model.h5"

correction:
  use_glasses_detection: false
  use_smile_detection: false
  use_bias_correction: false
```

### For Balanced Performance
```yaml
orchestrator:
  use_parallel_detection: false
  use_temporal: true

detection:
  use_dnn: true

classification:
  use_ensemble: false

correction:
  use_glasses_detection: true
  use_smile_detection: true
  use_bias_correction: true

temporal:
  window_size: 5
  smoothing_method: "moving_average"
```

## Troubleshooting

### Model Not Found Error
```
Error: Could not load model from models/expression_model.h5
```

**Solution:** Make sure you have trained a model first:
```bash
python train.py
```

### No Faces Detected
**Solutions:**
- Adjust confidence threshold in config
- Try different detection method (DNN vs Haar)
- Ensure good lighting in image/video
- Check if face is clearly visible

### Slow Performance
**Solutions:**
- Disable parallel detection for single-core systems
- Disable temporal smoothing for single images
- Use Haar Cascade instead of DNN
- Disable correction agents
- Use single model instead of ensemble

### Import Errors
```
ModuleNotFoundError: No module named 'cv2'
```

**Solution:**
```bash
pip install -r requirements.txt
```

## System Requirements

### Minimum
- Python 3.7+
- 4GB RAM
- CPU: Dual-core 2GHz
- Webcam (for webcam mode)

### Recommended
- Python 3.8+
- 8GB RAM
- CPU: Quad-core 2.5GHz+
- GPU with CUDA (for faster inference)
- HD Webcam

## Performance Tips

1. **For real-time processing:**
   - Use Haar Cascade detection
   - Disable ensemble classification
   - Set smaller temporal window (3-5 frames)
   - Disable some correction agents

2. **For best accuracy:**
   - Use DNN detection
   - Enable ensemble with 3+ models
   - Use soft voting
   - Enable all correction agents
   - Use median filtering for temporal

3. **For video processing:**
   - Enable temporal smoothing
   - Use larger window (7-10 frames)
   - Enable parallel detection
   - Process at lower FPS if needed

## Next Steps

1. **Train your own models:**
   ```bash
   python train.py
   ```

2. **Customize agents:**
   - Edit agent configurations in `agents/config.yaml`
   - Modify agent behavior in respective files

3. **Extend the system:**
   - Add new detection methods
   - Implement custom correction agents
   - Create specialized classifiers

4. **Deploy:**
   - Use the orchestrator in your application
   - Integrate with web services
   - Set up batch processing

## Examples Directory

Create a test script `test_agents.py`:

```python
#!/usr/bin/env python3
import cv2
import yaml
from agents import OrchestratorAgent

def test_image(image_path):
    """Test on single image"""
    config = yaml.safe_load(open('agents/config.yaml'))
    orchestrator = OrchestratorAgent(config=config)

    image = cv2.imread(image_path)
    results = orchestrator.process({'image': image})

    print(f"Faces detected: {results['faces_detected']}")
    print(f"Processing time: {results['processing_time']*1000:.1f}ms")

    for i, pred in enumerate(results['predictions']):
        print(f"\nFace {i+1}:")
        print(f"  Emotion: {pred['emotion']}")
        print(f"  Confidence: {pred['confidence']:.2%}")

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        test_image(sys.argv[1])
    else:
        print("Usage: python test_agents.py <image_path>")
```

Run it:
```bash
python test_agents.py path/to/image.jpg
```

## Support

For issues or questions:
1. Check the full documentation in `agents/README.md`
2. Review the architecture summary in `MULTI_AGENT_SYSTEM_SUMMARY.md`
3. Examine example code in `multi_agent_demo.py`

## License

See main project LICENSE file.
