#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Training script for ensemble models with cross-validation and advanced techniques.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from tensorflow.keras.utils import to_categorical

# Import model classes
from models.expression_classifier import ExpressionClassifier
from models.improved_classifier import ImprovedExpressionClassifier
from models.attention_classifier import AttentionClassifier
from models.resnet_classifier import ResNetClassifier
from models.ensemble_classifier import EnsembleClassifier, create_default_ensemble

# Import utilities
from utils.augmentation import create_augmentation_pipeline
from utils.metrics import ModelEvaluator, compare_models, plot_model_comparison


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train ensemble of facial expression recognition models"
    )
    parser.add_argument("--data", type=str, required=True,
                        help="Path to dataset file (CSV format)")
    parser.add_argument("--output-dir", type=str, default="models/ensemble",
                        help="Directory to save trained models")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs per model")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for training")
    parser.add_argument("--val-split", type=float, default=0.2,
                        help="Validation split ratio")
    parser.add_argument("--augmentation", type=str, default='medium',
                        choices=['light', 'medium', 'heavy'],
                        help="Data augmentation level")
    parser.add_argument("--use-pretrained", action="store_true",
                        help="Use transfer learning with pre-trained models")
    parser.add_argument("--cross-validation", action="store_true",
                        help="Use cross-validation for weight optimization")
    parser.add_argument("--cv-folds", type=int, default=5,
                        help="Number of cross-validation folds")
    parser.add_argument("--voting", type=str, default='confidence_weighted',
                        choices=['soft', 'hard', 'confidence_weighted'],
                        help="Ensemble voting strategy")
    parser.add_argument("--train-all", action="store_true",
                        help="Train all model architectures (default)")
    parser.add_argument("--train-basic", action="store_true",
                        help="Train basic CNN only")
    parser.add_argument("--train-attention", action="store_true",
                        help="Train attention model only")
    parser.add_argument("--train-resnet", action="store_true",
                        help="Train ResNet model only")
    return parser.parse_args()


def load_fer_dataset(csv_path):
    """
    Load the Facial Expression Recognition dataset.

    Args:
        csv_path: Path to the CSV file

    Returns:
        X: Image data (N, 48, 48, 1)
        y: One-hot encoded labels
    """
    print(f"Loading dataset from {csv_path}...")

    # Load CSV file
    df = pd.read_csv(csv_path)

    # Extract pixel data and convert to numpy arrays
    pixels = df['pixels'].apply(lambda x: np.array(x.split(), dtype='float32'))
    X = np.stack(pixels.values)

    # Reshape to 48x48 images
    X = X.reshape(-1, 48, 48, 1)

    # Normalize pixel values to [0, 1]
    X = X / 255.0

    # Extract labels
    y = df['emotion'].values

    # Convert to one-hot encoding
    y = to_categorical(y)

    print(f"Dataset loaded: {X.shape[0]} samples, {y.shape[1]} classes")

    return X, y


def train_single_model(model, model_name, X_train, y_train, X_val, y_val,
                       epochs, batch_size, save_path, use_augmentation=True):
    """
    Train a single model with data augmentation.

    Args:
        model: Model instance to train
        model_name: Name of the model for logging
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        epochs: Number of epochs
        batch_size: Batch size
        save_path: Path to save the model
        use_augmentation: Whether to use data augmentation

    Returns:
        Training history
    """
    print(f"\n{'='*70}")
    print(f"Training {model_name}")
    print(f"{'='*70}")

    if use_augmentation:
        # Use data augmentation
        from utils.augmentation import AdvancedAugmentation
        augmenter = create_augmentation_pipeline('medium')
        datagen = augmenter.get_keras_generator()

        # Train with data augmentation
        history = model.model.fit(
            datagen.flow(X_train, y_train, batch_size=batch_size),
            steps_per_epoch=len(X_train) // batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=_get_callbacks(save_path),
            verbose=1
        )
    else:
        # Train without data augmentation
        history = model.train(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            batch_size=batch_size,
            epochs=epochs,
            model_save_path=save_path
        )

    print(f"\n{model_name} training completed!")
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")

    return history


def _get_callbacks(save_path):
    """Get training callbacks."""
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

    callbacks = [
        ModelCheckpoint(
            save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]

    return callbacks


def train_ensemble_models(args):
    """
    Train ensemble of models.

    Args:
        args: Command line arguments

    Returns:
        Trained ensemble classifier
    """
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load dataset
    X, y = load_fer_dataset(args.data)

    # Split into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.val_split, random_state=42, stratify=y
    )

    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")

    # Determine which models to train
    train_all = args.train_all or not (args.train_basic or args.train_attention or args.train_resnet)

    # Initialize models and training configuration
    models_to_train = []
    model_names = []
    model_save_paths = []

    input_shape = (48, 48, 1)

    # Basic CNN
    if train_all or args.train_basic:
        models_to_train.append(
            ImprovedExpressionClassifier(input_shape=input_shape)
        )
        model_names.append("Improved CNN")
        model_save_paths.append(os.path.join(args.output_dir, "improved_cnn.h5"))

    # Attention model
    if train_all or args.train_attention:
        models_to_train.append(
            AttentionClassifier(input_shape=input_shape)
        )
        model_names.append("Attention CNN")
        model_save_paths.append(os.path.join(args.output_dir, "attention_cnn.h5"))

    # ResNet model
    if train_all or args.train_resnet:
        models_to_train.append(
            ResNetClassifier(input_shape=input_shape, use_pretrained=None)
        )
        model_names.append("ResNet")
        model_save_paths.append(os.path.join(args.output_dir, "resnet.h5"))

    # Train pre-trained models if requested
    if args.use_pretrained and train_all:
        # VGG16-based model
        models_to_train.append(
            ResNetClassifier(input_shape=input_shape, use_pretrained='vgg16')
        )
        model_names.append("VGG16 Transfer")
        model_save_paths.append(os.path.join(args.output_dir, "vgg16_transfer.h5"))

        # EfficientNet-based model
        models_to_train.append(
            ResNetClassifier(input_shape=input_shape, use_pretrained='efficientnet')
        )
        model_names.append("EfficientNet Transfer")
        model_save_paths.append(os.path.join(args.output_dir, "efficientnet_transfer.h5"))

    print(f"\nTraining {len(models_to_train)} models:")
    for name in model_names:
        print(f"  - {name}")

    # Train each model
    histories = []
    trained_models = []

    for model, name, save_path in zip(models_to_train, model_names, model_save_paths):
        history = train_single_model(
            model, name,
            X_train, y_train,
            X_val, y_val,
            args.epochs,
            args.batch_size,
            save_path,
            use_augmentation=True
        )
        histories.append(history)
        trained_models.append(model)

    # Create ensemble
    print(f"\n{'='*70}")
    print("Creating Ensemble Model")
    print(f"{'='*70}")

    ensemble = EnsembleClassifier(
        models=trained_models,
        voting=args.voting
    )

    # Optimize ensemble weights
    if args.cross_validation:
        print("\nOptimizing ensemble weights using cross-validation...")
        ensemble.cross_validate_weights(X_train, y_train, n_folds=args.cv_folds)
    else:
        print("\nOptimizing ensemble weights using validation set...")
        ensemble.update_weights_from_performance(X_val, y_val)

    # Evaluate individual models and ensemble
    print(f"\n{'='*70}")
    print("Model Evaluation")
    print(f"{'='*70}")

    evaluator = ModelEvaluator()
    all_metrics = []

    # Evaluate individual models
    for model, name in zip(trained_models, model_names):
        print(f"\nEvaluating {name}...")
        predictions = model.predict_batch(X_val)
        metrics = evaluator.evaluate(y_val, predictions, predictions)
        all_metrics.append(metrics)
        evaluator.print_metrics(metrics)

    # Evaluate ensemble
    print(f"\nEvaluating Ensemble Model...")
    ensemble_predictions = ensemble.predict_batch(X_val)
    ensemble_metrics = evaluator.evaluate(y_val, ensemble_predictions, ensemble_predictions)
    all_metrics.append(ensemble_metrics)
    model_names_with_ensemble = model_names + ["Ensemble"]
    evaluator.print_metrics(ensemble_metrics)

    # Compare models
    compare_models(all_metrics, model_names_with_ensemble, metric='f1_macro')

    # Plot comparisons
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # Plot model comparison
    plot_model_comparison(
        all_metrics,
        model_names_with_ensemble,
        save_path=os.path.join(plot_dir, "model_comparison.png")
    )

    # Plot confusion matrix for ensemble
    evaluator.plot_confusion_matrix(
        ensemble_metrics['confusion_matrix'],
        save_path=os.path.join(plot_dir, "ensemble_confusion_matrix.png"),
        normalize=True
    )

    # Plot per-class metrics
    evaluator.plot_per_class_metrics(
        ensemble_metrics,
        save_path=os.path.join(plot_dir, "ensemble_per_class_metrics.png")
    )

    # Save ensemble
    print(f"\nSaving ensemble model...")
    ensemble.save(args.output_dir)

    # Generate report
    report_path = os.path.join(args.output_dir, "training_report.txt")
    generate_training_report(
        report_path,
        model_names_with_ensemble,
        all_metrics,
        ensemble.weights,
        args
    )

    print(f"\n{'='*70}")
    print("Training Complete!")
    print(f"{'='*70}")
    print(f"Models saved to: {args.output_dir}")
    print(f"Plots saved to: {plot_dir}")
    print(f"Training report saved to: {report_path}")

    return ensemble


def generate_training_report(report_path, model_names, metrics_list, ensemble_weights, args):
    """
    Generate a comprehensive training report.

    Args:
        report_path: Path to save the report
        model_names: List of model names
        metrics_list: List of metrics for each model
        ensemble_weights: Ensemble model weights
        args: Command line arguments
    """
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("ENSEMBLE MODEL TRAINING REPORT\n")
        f.write("="*70 + "\n\n")

        # Training configuration
        f.write("Training Configuration:\n")
        f.write("-"*70 + "\n")
        f.write(f"Dataset: {args.data}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Batch Size: {args.batch_size}\n")
        f.write(f"Validation Split: {args.val_split}\n")
        f.write(f"Augmentation Level: {args.augmentation}\n")
        f.write(f"Voting Strategy: {args.voting}\n")
        f.write(f"Cross-Validation: {args.cross_validation}\n")
        if args.cross_validation:
            f.write(f"CV Folds: {args.cv_folds}\n")
        f.write("\n")

        # Model performance
        f.write("Model Performance:\n")
        f.write("-"*70 + "\n")
        for name, metrics in zip(model_names[:-1], metrics_list[:-1]):
            f.write(f"\n{name}:\n")
            f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"  F1 Score (Macro): {metrics['f1_macro']:.4f}\n")
            f.write(f"  Precision (Macro): {metrics['precision_macro']:.4f}\n")
            f.write(f"  Recall (Macro): {metrics['recall_macro']:.4f}\n")

        # Ensemble weights
        f.write("\nEnsemble Weights:\n")
        f.write("-"*70 + "\n")
        for name, weight in zip(model_names[:-1], ensemble_weights):
            f.write(f"{name}: {weight:.4f}\n")

        # Ensemble performance
        f.write("\nEnsemble Performance:\n")
        f.write("-"*70 + "\n")
        ensemble_metrics = metrics_list[-1]
        f.write(f"Accuracy: {ensemble_metrics['accuracy']:.4f}\n")
        f.write(f"F1 Score (Macro): {ensemble_metrics['f1_macro']:.4f}\n")
        f.write(f"Precision (Macro): {ensemble_metrics['precision_macro']:.4f}\n")
        f.write(f"Recall (Macro): {ensemble_metrics['recall_macro']:.4f}\n")

        # Performance improvement
        f.write("\nPerformance Improvement:\n")
        f.write("-"*70 + "\n")
        best_single_acc = max([m['accuracy'] for m in metrics_list[:-1]])
        best_single_f1 = max([m['f1_macro'] for m in metrics_list[:-1]])
        ensemble_acc = ensemble_metrics['accuracy']
        ensemble_f1 = ensemble_metrics['f1_macro']

        f.write(f"Best Single Model Accuracy: {best_single_acc:.4f}\n")
        f.write(f"Ensemble Accuracy: {ensemble_acc:.4f}\n")
        f.write(f"Accuracy Improvement: {(ensemble_acc - best_single_acc):.4f} "
                f"({((ensemble_acc - best_single_acc) / best_single_acc * 100):.2f}%)\n\n")

        f.write(f"Best Single Model F1: {best_single_f1:.4f}\n")
        f.write(f"Ensemble F1: {ensemble_f1:.4f}\n")
        f.write(f"F1 Improvement: {(ensemble_f1 - best_single_f1):.4f} "
                f"({((ensemble_f1 - best_single_f1) / best_single_f1 * 100):.2f}%)\n")

        f.write("\n" + "="*70 + "\n")

    print(f"Training report saved to {report_path}")


def main():
    """Main function."""
    args = parse_arguments()

    # Check if dataset exists
    if not os.path.isfile(args.data):
        print(f"Error: Dataset file '{args.data}' not found.")
        return

    # Train ensemble
    ensemble = train_ensemble_models(args)

    print("\nEnsemble training completed successfully!")
    print(f"Use the saved models in '{args.output_dir}' for inference.")


if __name__ == "__main__":
    main()
