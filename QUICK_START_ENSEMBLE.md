# Quick Start Guide - Ensemble Model System

This guide provides quick examples for using the new ensemble model system.

## Installation Requirements

Ensure you have all required packages:
```bash
pip install numpy opencv-python tensorflow matplotlib pandas scikit-learn pillow tqdm seaborn
```

## Training the Ensemble

### Basic Training
Train all models with default settings:
```bash
python train_ensemble.py --data data/fer2013.csv --epochs 50
```

### Advanced Training with Cross-Validation
```bash
python train_ensemble.py \
    --data data/fer2013.csv \
    --epochs 50 \
    --batch-size 32 \
    --augmentation medium \
    --cross-validation \
    --cv-folds 5 \
    --voting confidence_weighted
```

### Train Specific Models Only
```bash
# Train only attention model
python train_ensemble.py --data data/fer2013.csv --train-attention --epochs 50

# Train attention and ResNet
python train_ensemble.py --data data/fer2013.csv --train-attention --train-resnet --epochs 50
```

### Transfer Learning
```bash
python train_ensemble.py \
    --data data/fer2013.csv \
    --use-pretrained \
    --epochs 30 \
    --batch-size 16
```

## Using Individual Models

### 1. Attention Classifier
```python
from models.attention_classifier import AttentionClassifier
import cv2

# Initialize model
model = AttentionClassifier(input_shape=(48, 48, 1))

# Train
model.train(X_train, y_train, X_val, y_val, epochs=50, batch_size=32,
            model_save_path='models/attention_model.h5')

# Predict
face_image = cv2.imread('face.jpg')
expression, probabilities = model.predict(face_image)
print(f"Expression: {expression}")
print(f"Probabilities: {probabilities}")

# Get attention maps for visualization
attention_maps = model.get_attention_maps(face_image)
```

### 2. ResNet Classifier
```python
from models.resnet_classifier import ResNetClassifier

# Custom ResNet (no pre-training)
model = ResNetClassifier(input_shape=(48, 48, 1), use_pretrained=None)

# Or with transfer learning
model = ResNetClassifier(input_shape=(48, 48, 1),
                         use_pretrained='efficientnet',
                         freeze_base=True)

# Train
model.train(X_train, y_train, X_val, y_val, epochs=50)

# Fine-tune later
model.unfreeze_base_layers(num_layers=20)
model.train(X_train, y_train, X_val, y_val, epochs=20)

# Predict
expression, probabilities = model.predict(face_image)
```

### 3. Ensemble Classifier
```python
from models.ensemble_classifier import EnsembleClassifier
from models.attention_classifier import AttentionClassifier
from models.resnet_classifier import ResNetClassifier
from models.improved_classifier import ImprovedExpressionClassifier

# Create individual models
model1 = AttentionClassifier(model_path='models/ensemble/attention_cnn.h5')
model2 = ResNetClassifier(model_path='models/ensemble/resnet.h5')
model3 = ImprovedExpressionClassifier(model_path='models/ensemble/improved_cnn.h5')

# Create ensemble
ensemble = EnsembleClassifier(
    models=[model1, model2, model3],
    voting='confidence_weighted'
)

# Optimize weights on validation set
ensemble.update_weights_from_performance(X_val, y_val)

# Predict
expression, probabilities = ensemble.predict(face_image)

# Get predictions from all models
expression, probabilities, all_preds = ensemble.predict(face_image,
                                                        return_all_predictions=True)

# Check model agreement
agreement = ensemble.get_model_agreement(face_image)
print(f"Agreement rate: {agreement['agreement_rate']:.2f}")
print(f"Consensus: {agreement['consensus']}")
```

## Using Advanced Augmentation

```python
from utils.augmentation import create_augmentation_pipeline, AdvancedAugmentation
import numpy as np

# Create augmentation pipeline
augmenter = create_augmentation_pipeline('medium')  # 'light', 'medium', or 'heavy'

# Get Keras data generator
datagen = augmenter.get_keras_generator()

# Use with model training
history = model.model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    steps_per_epoch=len(X_train) // 32,
    epochs=50,
    validation_data=(X_val, y_val)
)

# Apply specific augmentations
aug = AdvancedAugmentation()
augmented_image = aug.apply_cutout(image, n_holes=2, hole_size=8)
augmented_image = aug.apply_clahe(image)
mixed_image = aug.apply_mixup(image1, image2, alpha=0.2)
```

## Comprehensive Model Evaluation

```python
from utils.metrics import ModelEvaluator, compare_models, plot_model_comparison
import numpy as np

# Initialize evaluator
evaluator = ModelEvaluator()

# Get predictions
predictions = model.predict_batch(X_test)

# Evaluate
metrics = evaluator.evaluate(y_test, predictions, predictions)

# Print metrics
evaluator.print_metrics(metrics)

# Visualize confusion matrix
evaluator.plot_confusion_matrix(
    metrics['confusion_matrix'],
    save_path='confusion_matrix.png',
    normalize=True
)

# Plot per-class metrics
evaluator.plot_per_class_metrics(
    metrics,
    save_path='per_class_metrics.png'
)

# Plot ROC curves
evaluator.plot_roc_curves(
    y_test,
    predictions,
    save_path='roc_curves.png'
)

# Generate classification report
report = evaluator.generate_classification_report(
    y_test,
    predictions,
    save_path='classification_report.txt'
)
```

## Comparing Multiple Models

```python
from utils.metrics import compare_models, plot_model_comparison

# Evaluate multiple models
model1_metrics = evaluator.evaluate(y_test, model1_predictions, model1_predictions)
model2_metrics = evaluator.evaluate(y_test, model2_predictions, model2_predictions)
ensemble_metrics = evaluator.evaluate(y_test, ensemble_predictions, ensemble_predictions)

# Compare
metrics_list = [model1_metrics, model2_metrics, ensemble_metrics]
model_names = ['Attention CNN', 'ResNet', 'Ensemble']

compare_models(metrics_list, model_names, metric='f1_macro')

# Plot comparison
plot_model_comparison(
    metrics_list,
    model_names,
    save_path='model_comparison.png'
)
```

## Saving and Loading Ensemble

```python
# Save ensemble
ensemble.save('models/my_ensemble')

# Load ensemble
from models.ensemble_classifier import EnsembleClassifier
from models.attention_classifier import AttentionClassifier
from models.resnet_classifier import ResNetClassifier
from models.improved_classifier import ImprovedExpressionClassifier

loaded_ensemble = EnsembleClassifier.load(
    'models/my_ensemble',
    model_classes=[
        AttentionClassifier,
        ResNetClassifier,
        ImprovedExpressionClassifier
    ]
)
```

## Real-time Demo Integration

```python
# Integration example for real-time demo
import cv2
from models.ensemble_classifier import EnsembleClassifier
from utils.face_detector import FaceDetector

# Load ensemble
ensemble = EnsembleClassifier.load('models/ensemble', [
    AttentionClassifier,
    ResNetClassifier,
    ImprovedExpressionClassifier
])

# Initialize face detector
face_detector = FaceDetector()

# Capture video
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect faces
    faces = face_detector.detect_faces(frame)

    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]

        # Predict expression
        expression, probabilities = ensemble.predict(face_roi)

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f'{expression} ({probabilities[expression]:.2f})',
                    (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Emotion Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## Command-Line Reference

### train_ensemble.py Options

```
Required:
  --data DATA               Path to dataset CSV file

Optional:
  --output-dir DIR          Output directory (default: models/ensemble)
  --epochs N                Number of epochs (default: 50)
  --batch-size N            Batch size (default: 32)
  --val-split RATIO         Validation split (default: 0.2)
  --augmentation LEVEL      Augmentation level: light/medium/heavy (default: medium)
  --voting STRATEGY         Voting: soft/hard/confidence_weighted (default: confidence_weighted)
  --cross-validation        Use cross-validation for weight optimization
  --cv-folds N              Number of CV folds (default: 5)
  --use-pretrained          Use transfer learning
  --train-all               Train all models (default)
  --train-basic             Train basic CNN only
  --train-attention         Train attention model only
  --train-resnet            Train ResNet only
```

## Performance Tuning Tips

### For Better Accuracy
1. Use cross-validation: `--cross-validation --cv-folds 5`
2. Use transfer learning: `--use-pretrained`
3. Increase augmentation: `--augmentation heavy`
4. Train longer: `--epochs 100`

### For Faster Training
1. Reduce batch size: `--batch-size 16`
2. Use fewer models: `--train-attention --train-resnet`
3. Skip cross-validation
4. Use lighter augmentation: `--augmentation light`

### For Better Generalization
1. Use medium-heavy augmentation
2. Enable cross-validation
3. Use ensemble with diverse models
4. Monitor validation metrics closely

## Troubleshooting

### Out of Memory Errors
- Reduce batch size: `--batch-size 16`
- Train models individually
- Don't use transfer learning or use smaller pre-trained models
- Reduce image size in preprocessing

### Training Too Slow
- Reduce epochs
- Train on GPU if available
- Use smaller models (skip transfer learning)
- Reduce augmentation complexity

### Low Accuracy
- Increase training data
- Use heavier augmentation
- Train for more epochs
- Use transfer learning
- Check data quality and labels

## Next Steps

1. Train your first ensemble:
   ```bash
   python train_ensemble.py --data data/fer2013.csv --epochs 50
   ```

2. Evaluate results in `models/ensemble/training_report.txt`

3. Check visualizations in `models/ensemble/plots/`

4. Integrate best model into your application

5. Fine-tune based on your specific use case

For detailed information, see `ENSEMBLE_IMPROVEMENTS.md`.
