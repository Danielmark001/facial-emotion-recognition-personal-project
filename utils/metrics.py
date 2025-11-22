#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Comprehensive evaluation metrics for facial expression recognition.
Includes confusion matrix, F1 score, precision, recall, and visualization utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score,
    roc_curve
)


EXPRESSION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']


class ModelEvaluator:
    """Comprehensive model evaluation with various metrics."""

    def __init__(self, class_labels=None):
        """
        Initialize the evaluator.

        Args:
            class_labels: List of class label names
        """
        self.class_labels = class_labels or EXPRESSION_LABELS

    def evaluate(self, y_true, y_pred, y_pred_proba=None):
        """
        Evaluate model performance with comprehensive metrics.

        Args:
            y_true: True labels (one-hot encoded or integer labels)
            y_pred: Predicted labels (one-hot encoded or integer labels)
            y_pred_proba: Predicted probabilities (optional, for AUC calculation)

        Returns:
            Dictionary containing all evaluation metrics
        """
        # Convert one-hot to integer labels if needed
        if len(y_true.shape) > 1 and y_true.shape[1] > 1:
            y_true = np.argmax(y_true, axis=1)
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)

        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
            'f1_per_class': f1_score(y_true, y_pred, average=None),
            'precision_macro': precision_score(y_true, y_pred, average='macro'),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted'),
            'precision_per_class': precision_score(y_true, y_pred, average=None),
            'recall_macro': recall_score(y_true, y_pred, average='macro'),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted'),
            'recall_per_class': recall_score(y_true, y_pred, average=None),
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }

        # Calculate AUC if probabilities are provided
        if y_pred_proba is not None:
            try:
                # Convert to one-hot if needed
                y_true_onehot = np.eye(len(self.class_labels))[y_true]
                metrics['auc_macro'] = roc_auc_score(
                    y_true_onehot, y_pred_proba, average='macro', multi_class='ovr'
                )
                metrics['auc_weighted'] = roc_auc_score(
                    y_true_onehot, y_pred_proba, average='weighted', multi_class='ovr'
                )
            except Exception as e:
                print(f"Warning: Could not calculate AUC: {e}")

        return metrics

    def print_metrics(self, metrics):
        """
        Print evaluation metrics in a formatted way.

        Args:
            metrics: Dictionary of metrics from evaluate()
        """
        print("\n" + "=" * 60)
        print("MODEL EVALUATION METRICS")
        print("=" * 60)
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1 Score (Macro): {metrics['f1_macro']:.4f}")
        print(f"F1 Score (Weighted): {metrics['f1_weighted']:.4f}")
        print(f"Precision (Macro): {metrics['precision_macro']:.4f}")
        print(f"Precision (Weighted): {metrics['precision_weighted']:.4f}")
        print(f"Recall (Macro): {metrics['recall_macro']:.4f}")
        print(f"Recall (Weighted): {metrics['recall_weighted']:.4f}")

        if 'auc_macro' in metrics:
            print(f"AUC (Macro): {metrics['auc_macro']:.4f}")
            print(f"AUC (Weighted): {metrics['auc_weighted']:.4f}")

        print("\nPer-Class Metrics:")
        print("-" * 60)
        print(f"{'Class':<15} {'F1':<10} {'Precision':<12} {'Recall':<10}")
        print("-" * 60)
        for i, label in enumerate(self.class_labels):
            print(f"{label:<15} {metrics['f1_per_class'][i]:<10.4f} "
                  f"{metrics['precision_per_class'][i]:<12.4f} "
                  f"{metrics['recall_per_class'][i]:<10.4f}")
        print("=" * 60 + "\n")

    def plot_confusion_matrix(self, confusion_mat, save_path=None, normalize=False):
        """
        Plot confusion matrix.

        Args:
            confusion_mat: Confusion matrix array
            save_path: Path to save the plot (optional)
            normalize: Whether to normalize the confusion matrix
        """
        if normalize:
            confusion_mat = confusion_mat.astype('float') / confusion_mat.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            confusion_mat,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.class_labels,
            yticklabels=self.class_labels,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
        )
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")

        plt.show()

    def plot_per_class_metrics(self, metrics, save_path=None):
        """
        Plot per-class F1, Precision, and Recall scores.

        Args:
            metrics: Dictionary of metrics from evaluate()
            save_path: Path to save the plot (optional)
        """
        x = np.arange(len(self.class_labels))
        width = 0.25

        fig, ax = plt.subplots(figsize=(12, 6))
        rects1 = ax.bar(x - width, metrics['f1_per_class'], width, label='F1 Score', color='skyblue')
        rects2 = ax.bar(x, metrics['precision_per_class'], width, label='Precision', color='lightcoral')
        rects3 = ax.bar(x + width, metrics['recall_per_class'], width, label='Recall', color='lightgreen')

        ax.set_xlabel('Emotion Class', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.class_labels, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(0, 1.0)

        # Add value labels on bars
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height:.2f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)

        autolabel(rects1)
        autolabel(rects2)
        autolabel(rects3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Per-class metrics plot saved to {save_path}")

        plt.show()

    def plot_roc_curves(self, y_true, y_pred_proba, save_path=None):
        """
        Plot ROC curves for multi-class classification.

        Args:
            y_true: True labels (integer labels)
            y_pred_proba: Predicted probabilities (N, num_classes)
            save_path: Path to save the plot (optional)
        """
        # Convert to one-hot if needed
        if len(y_true.shape) > 1:
            y_true = np.argmax(y_true, axis=1)
        y_true_onehot = np.eye(len(self.class_labels))[y_true]

        plt.figure(figsize=(10, 8))

        # Plot ROC curve for each class
        for i, label in enumerate(self.class_labels):
            fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_pred_proba[:, i])
            auc = roc_auc_score(y_true_onehot[:, i], y_pred_proba[:, i])
            plt.plot(fpr, tpr, label=f'{label} (AUC = {auc:.2f})')

        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Multi-Class Classification', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right')
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")

        plt.show()

    def generate_classification_report(self, y_true, y_pred, save_path=None):
        """
        Generate and optionally save a detailed classification report.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the report (optional)

        Returns:
            Classification report as string
        """
        # Convert one-hot to integer labels if needed
        if len(y_true.shape) > 1 and y_true.shape[1] > 1:
            y_true = np.argmax(y_true, axis=1)
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred = np.argmax(y_pred, axis=1)

        report = classification_report(
            y_true, y_pred,
            target_names=self.class_labels,
            digits=4
        )

        print("\nDetailed Classification Report:")
        print(report)

        if save_path:
            with open(save_path, 'w') as f:
                f.write("FACIAL EXPRESSION RECOGNITION - CLASSIFICATION REPORT\n")
                f.write("=" * 70 + "\n\n")
                f.write(report)
            print(f"Classification report saved to {save_path}")

        return report


def compare_models(model_metrics_list, model_names, metric='f1_macro'):
    """
    Compare multiple models based on a specific metric.

    Args:
        model_metrics_list: List of metrics dictionaries from different models
        model_names: List of model names
        metric: Metric to compare (default: 'f1_macro')

    Returns:
        Sorted list of (model_name, metric_value) tuples
    """
    comparisons = []
    for name, metrics in zip(model_names, model_metrics_list):
        if metric in metrics:
            comparisons.append((name, metrics[metric]))

    # Sort by metric value in descending order
    comparisons.sort(key=lambda x: x[1], reverse=True)

    print(f"\nModel Comparison ({metric}):")
    print("-" * 50)
    for rank, (name, value) in enumerate(comparisons, 1):
        print(f"{rank}. {name:<30} {value:.4f}")
    print("-" * 50 + "\n")

    return comparisons


def plot_model_comparison(model_metrics_list, model_names, save_path=None):
    """
    Plot comparison of multiple models across key metrics.

    Args:
        model_metrics_list: List of metrics dictionaries from different models
        model_names: List of model names
        save_path: Path to save the plot (optional)
    """
    metrics_to_plot = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']
    x = np.arange(len(metrics_to_plot))
    width = 0.8 / len(model_names)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (name, metrics) in enumerate(zip(model_names, model_metrics_list)):
        values = [metrics.get(metric, 0) for metric in metrics_to_plot]
        offset = width * (i - len(model_names) / 2 + 0.5)
        ax.bar(x + offset, values, width, label=name)

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Accuracy', 'F1 (Macro)', 'Precision (Macro)', 'Recall (Macro)'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to {save_path}")

    plt.show()


def calculate_ensemble_metrics(predictions_list, y_true, voting='soft'):
    """
    Calculate metrics for ensemble predictions.

    Args:
        predictions_list: List of prediction arrays from different models
        y_true: True labels
        voting: 'soft' (average probabilities) or 'hard' (majority vote)

    Returns:
        Dictionary of ensemble metrics
    """
    if voting == 'soft':
        # Average probabilities
        ensemble_proba = np.mean(predictions_list, axis=0)
        ensemble_pred = np.argmax(ensemble_proba, axis=1)
    else:
        # Majority voting
        predictions_int = [np.argmax(pred, axis=1) for pred in predictions_list]
        ensemble_pred = np.apply_along_axis(
            lambda x: np.bincount(x).argmax(),
            axis=0,
            arr=np.array(predictions_int)
        )
        ensemble_proba = None

    # Convert y_true if needed
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)

    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(y_true, ensemble_pred, ensemble_proba)

    return metrics
