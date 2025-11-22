# Multi-Agent System Architecture Diagram

## Complete System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                                                              │
│                         MULTI-AGENT ORCHESTRATOR                             │
│                    OrchestratorAgent (orchestrator.py)                       │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         PROCESSING PIPELINE                            │ │
│  │                                                                        │ │
│  │  ┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌─────────┐ │ │
│  │  │   Stage 1   │ → │   Stage 2    │ → │   Stage 3    │ → │ Stage 4 │ │ │
│  │  │  Detection  │   │Classification│   │  Correction  │   │Temporal │ │ │
│  │  └─────────────┘   └──────────────┘   └──────────────┘   └─────────┘ │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
         │                      │                      │                │
         ▼                      ▼                      ▼                ▼
┌─────────────────┐   ┌──────────────────┐   ┌──────────────┐   ┌────────────┐
│  DETECTION      │   │  CLASSIFICATION  │   │  CORRECTION  │   │  TEMPORAL  │
│  AGENTS         │   │  AGENTS          │   │  AGENTS      │   │  AGENT     │
│  (parallel)     │   │  (ensemble)      │   │  (pipeline)  │   │  (history) │
└─────────────────┘   └──────────────────┘   └──────────────┘   └────────────┘
         │                      │                      │                │
         │                      │                      │                │
    ┌────┴────┬────┐       ┌───┴───┐         ┌───────┼──────┐         │
    ▼         ▼    ▼       ▼       ▼         ▼       ▼      ▼         ▼
┌────────┐ ┌────┐ ┌───┐ ┌────┐ ┌─────┐  ┌───────┐ ┌────┐ ┌────┐  ┌────────┐
│  DNN   │ │HOG │ │Haar│ │CNN1│ │CNN2 │  │Glasses│ │Smile│ │Bias│  │Sliding │
│Detector│ │Det.│ │Det.│ │Clf │ │Clf  │  │Detect │ │Det. │ │Corr│  │Window  │
└────────┘ └────┘ └───┘ └────┘ └─────┘  └───────┘ └────┘ └────┘  └────────┘
                              │                                         │
                              ▼                                         ▼
                         ┌─────────┐                              ┌──────────┐
                         │ Voting  │                              │Smoothing │
                         │Hard/Soft│                              │Algorithms│
                         └─────────┘                              └──────────┘
```

## Component Details

### Layer 1: Base Infrastructure

```
┌──────────────────────────────────────────────────────────────────┐
│                    BASE AGENT (base_agent.py)                     │
│                                                                   │
│  ┌────────────┐  ┌──────────────┐  ┌─────────────┐  ┌─────────┐ │
│  │  Message   │  │    State     │  │  Threading  │  │ Logging │ │
│  │  Passing   │  │  Management  │  │   Support   │  │ System  │ │
│  └────────────┘  └──────────────┘  └─────────────┘  └─────────┘ │
│                                                                   │
│  Components:                                                      │
│  • AgentType (enum)                                              │
│  • AgentMessage (dataclass)                                      │
│  • BaseAgent (abstract class)                                    │
│  • Priority Queue                                                │
│  • Thread Management                                             │
└──────────────────────────────────────────────────────────────────┘
```

### Layer 2: Detection Agents

```
┌─────────────────────────────────────────────────────────────────────┐
│               DETECTION AGENTS (detection_agent.py)                  │
│                                                                      │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐  │
│  │ DNNDetectionAgent│  │ HOGDetectionAgent│  │ HaarDetectionAgent│ │
│  ├──────────────────┤  ├──────────────────┤  ├──────────────────┤  │
│  │ • OpenCV DNN     │  │ • dlib HOG       │  │ • Haar Cascade   │  │
│  │ • Caffe Model    │  │ • Fallback: Haar │  │ • Fast & Light   │  │
│  │ • High Accuracy  │  │ • Good for Front │  │ • Real-time      │  │
│  │ • Confidence: 0.5│  │ • Upsampling: 1  │  │ • Scale: 1.1     │  │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘  │
│                                                                      │
│  Aggregation:                                                        │
│  • Union (Non-Maximum Suppression)                                  │
│  • Majority Voting                                                  │
│  • Parallel Execution                                               │
└─────────────────────────────────────────────────────────────────────┘
```

### Layer 3: Classification Agents

```
┌────────────────────────────────────────────────────────────────────┐
│            CLASSIFICATION AGENTS (classification_agent.py)          │
│                                                                     │
│  ┌──────────────────────┐  ┌───────────────────────────────────┐  │
│  │ ClassificationAgent  │  │ EnsembleClassificationAgent       │  │
│  ├──────────────────────┤  ├───────────────────────────────────┤  │
│  │ • Single CNN Model   │  │ • Multiple CNN Models             │  │
│  │ • 7 Emotions         │  │ • Hard Voting (majority)          │  │
│  │ • Softmax Output     │  │ • Soft Voting (avg probabilities) │  │
│  │ • Confidence Score   │  │ • Improved Accuracy               │  │
│  └──────────────────────┘  └───────────────────────────────────┘  │
│                                                                     │
│  Emotions: angry, disgust, fear, happy, sad, surprise, neutral     │
│  Input: 48x48 grayscale face images                                │
│  Output: Probabilities + Confidence                                │
└────────────────────────────────────────────────────────────────────┘
```

### Layer 4: Correction Agents

```
┌─────────────────────────────────────────────────────────────────────┐
│              CORRECTION AGENTS (correction_agent.py)                 │
│                                                                      │
│  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────────┐   │
│  │GlassesDetection │  │SmileDetection   │  │BiasCorrectAgent  │   │
│  │Agent            │  │Agent            │  │                  │   │
│  ├─────────────────┤  ├─────────────────┤  ├──────────────────┤   │
│  │ • Haar Cascade  │  │ • Haar Cascade  │  │ • Bayesian      │   │
│  │ • Edge Analysis │  │ • Brightness    │  │   Correction    │   │
│  │ • Upper Face    │  │ • Mouth Region  │  │ • Emotion Priors│   │
│  │ • Conf. Boost   │  │ • Happy Boost   │  │ • Low Conf Fix  │   │
│  └─────────────────┘  └─────────────────┘  └──────────────────┘   │
│                                                                      │
│  Purpose: Mitigate biases, improve accuracy, detect attributes      │
└─────────────────────────────────────────────────────────────────────┘
```

### Layer 5: Temporal Agent

```
┌──────────────────────────────────────────────────────────────────┐
│               TEMPORAL AGENT (temporal_agent.py)                  │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │              Smoothing Algorithms                            │ │
│  ├─────────────────┬──────────────────┬─────────────────────────┤ │
│  │ Moving Average  │ Exponential      │ Median Filtering       │ │
│  ├─────────────────┼──────────────────┼─────────────────────────┤ │
│  │ • Simple Avg    │ • Weighted Avg   │ • Robust to Outliers  │ │
│  │ • Equal Weights │ • Recent > Old   │ • Middle Value        │ │
│  │ • Window: 5     │ • Alpha: 0.3     │ • Window: 5           │ │
│  └─────────────────┴──────────────────┴─────────────────────────┘ │
│                                                                   │
│  Features:                                                        │
│  • Per-Face Tracking (up to 10 faces)                           │
│  • History Buffer (deque with maxlen)                           │
│  • Automatic Cleanup                                             │
│  • Face ID Management                                            │
└──────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
┌────────────┐
│   Input    │
│   Image    │
└─────┬──────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 1: Face Detection (Parallel)           │
│                                              │
│ DNN → faces_1  ┐                            │
│ HOG → faces_2  ├→ Aggregate → merged_faces  │
│ Haar→ faces_3  ┘   (NMS)                    │
└─────┬────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 2: Extract Face Images                 │
│                                              │
│ For each (x,y,w,h) in merged_faces:         │
│   face_img = image[y:y+h, x:x+w]            │
└─────┬────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 3: Emotion Classification              │
│                                              │
│ Model_1 → probs_1  ┐                        │
│ Model_2 → probs_2  ├→ Vote → final_probs   │
│ Model_3 → probs_3  ┘  (Soft/Hard)          │
└─────┬────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 4: Corrections (Sequential)            │
│                                              │
│ Glasses Detection → adjusted_probs_1        │
│       ↓                                      │
│ Smile Detection   → adjusted_probs_2        │
│       ↓                                      │
│ Bias Correction   → corrected_probs         │
└─────┬────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 5: Temporal Smoothing (Optional)       │
│                                              │
│ history[face_id].append(corrected_probs)    │
│ smoothed = smooth(history[face_id])         │
└─────┬────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Output Results                                │
│                                              │
│ • face_boxes: [(x,y,w,h), ...]              │
│ • predictions: [{emotion, confidence,        │
│                  probabilities}, ...]        │
│ • processing_time: float                     │
│ • pipeline_stats: dict                       │
└──────────────────────────────────────────────┘
```

## Message Passing Flow

```
User Code
   │
   ├─→ orchestrator.process(data)
   │      │
   │      ├─→ [Detection Agents in Parallel]
   │      │     │
   │      │     ├─→ dnn_agent.process()
   │      │     ├─→ hog_agent.process()
   │      │     └─→ haar_agent.process()
   │      │
   │      ├─→ Aggregate Results (NMS)
   │      │
   │      ├─→ [Classification Agent]
   │      │     └─→ ensemble.process()
   │      │           │
   │      │           ├─→ model_1.predict()
   │      │           ├─→ model_2.predict()
   │      │           └─→ vote()
   │      │
   │      ├─→ [Correction Agents Sequential]
   │      │     │
   │      │     ├─→ glasses.process()
   │      │     ├─→ smile.process()
   │      │     └─→ bias.process()
   │      │
   │      └─→ [Temporal Agent]
   │            └─→ temporal.process()
   │
   └─→ Results returned to user
```

## Configuration Hierarchy

```
config.yaml
├── orchestrator
│   ├── use_parallel_detection: bool
│   ├── detection_voting: str
│   └── use_temporal: bool
│
├── detection
│   ├── use_dnn: bool
│   ├── use_hog: bool
│   ├── use_haar: bool
│   ├── dnn
│   │   ├── confidence_threshold: float
│   │   └── model_path: str
│   ├── hog: {}
│   └── haar
│       ├── scale_factor: float
│       ├── min_neighbors: int
│       └── min_size: [int, int]
│
├── classification
│   ├── use_ensemble: bool
│   ├── ensemble
│   │   ├── model_paths: [str]
│   │   ├── voting_method: str
│   │   └── input_shape: [int, int, int]
│   └── single
│       ├── model_path: str
│       └── input_shape: [int, int, int]
│
├── correction
│   ├── use_glasses_detection: bool
│   ├── use_smile_detection: bool
│   ├── use_bias_correction: bool
│   ├── glasses
│   │   ├── edge_threshold: float
│   │   └── confidence_boost: float
│   ├── smile
│   │   ├── min_neighbors: int
│   │   ├── brightness_threshold: int
│   │   └── happy_boost: float
│   └── bias
│       ├── confidence_threshold: float
│       └── emotion_priors: {str: float}
│
└── temporal
    ├── window_size: int
    ├── smoothing_method: str
    ├── alpha: float
    └── max_tracked_faces: int
```

## File Dependencies

```
multi_agent_demo.py
    │
    ├─→ agents/__init__.py
    │      │
    │      ├─→ base_agent.py
    │      │      └─→ (stdlib: abc, enum, dataclasses, typing, time, threading, queue, logging)
    │      │
    │      ├─→ detection_agent.py
    │      │      ├─→ base_agent
    │      │      └─→ (cv2, numpy, os, urllib)
    │      │
    │      ├─→ classification_agent.py
    │      │      ├─→ base_agent
    │      │      └─→ (cv2, numpy, tensorflow, collections)
    │      │
    │      ├─→ correction_agent.py
    │      │      ├─→ base_agent
    │      │      └─→ (cv2, numpy)
    │      │
    │      ├─→ temporal_agent.py
    │      │      ├─→ base_agent
    │      │      └─→ (numpy, collections.deque)
    │      │
    │      └─→ orchestrator.py
    │             ├─→ base_agent
    │             ├─→ all agent modules
    │             └─→ (cv2, numpy, concurrent.futures, time)
    │
    ├─→ config.yaml
    └─→ (cv2, numpy, yaml, argparse, sys, pathlib)
```

## Execution Model

### Sequential Mode (use_parallel_detection: false)
```
Image → DNN → Faces → Classification → Correction → Temporal → Result
         (single detection agent)
```

### Parallel Mode (use_parallel_detection: true)
```
       ┌─→ DNN  ─┐
Image ─┼─→ HOG  ─┼→ Merge → Classification → Correction → Temporal → Result
       └─→ Haar ─┘
    (ThreadPoolExecutor)
```

### Real-time Video Mode
```
Frame_1 → Pipeline → Result_1 ┐
Frame_2 → Pipeline → Result_2 ├→ Temporal Agent maintains history
Frame_3 → Pipeline → Result_3 │   across frames for smoothing
Frame_N → Pipeline → Result_N ┘
```

## Performance Characteristics

```
┌─────────────────┬──────────┬─────────────┬──────────────┐
│ Component       │ Time/ms  │ Scalability │ Bottleneck   │
├─────────────────┼──────────┼─────────────┼──────────────┤
│ DNN Detection   │ 30-50    │ Image size  │ GPU/CPU      │
│ HOG Detection   │ 20-40    │ Image size  │ CPU          │
│ Haar Detection  │ 10-20    │ Image size  │ CPU          │
│ Classification  │ 20-100   │ # faces     │ Model size   │
│ Ensemble Vote   │ +5-10    │ # models    │ CPU          │
│ Corrections     │ 5-20     │ # faces     │ CPU          │
│ Temporal        │ 1-5      │ Window size │ Memory       │
│ NMS             │ 1-5      │ # detections│ CPU          │
├─────────────────┼──────────┼─────────────┼──────────────┤
│ TOTAL (typical) │ 50-200   │ Combined    │ Detection    │
└─────────────────┴──────────┴─────────────┴──────────────┘
```

## Memory Usage

```
┌──────────────────┬─────────────┬──────────────────┐
│ Component        │ Memory (MB) │ Notes            │
├──────────────────┼─────────────┼──────────────────┤
│ DNN Model        │ ~10         │ One-time load    │
│ CNN Model (1x)   │ ~50         │ Per model        │
│ CNN Model (3x)   │ ~150        │ Ensemble         │
│ Temporal History │ ~1-10       │ Per face tracked │
│ Image Buffers    │ ~5-20       │ Per frame        │
│ Python Runtime   │ ~50-100     │ Base             │
├──────────────────┼─────────────┼──────────────────┤
│ TOTAL (single)   │ ~115-190    │ Single model     │
│ TOTAL (ensemble) │ ~215-290    │ 3 models         │
└──────────────────┴─────────────┴──────────────────┘
```

This architecture provides a robust, scalable, and extensible system for facial emotion recognition with state-of-the-art multi-agent coordination.
