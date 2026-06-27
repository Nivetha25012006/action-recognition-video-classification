import os
import logging
from typing import List, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, 
    classification_report, 
    roc_curve, 
    auc, 
    precision_recall_fscore_support
)
from sklearn.preprocessing import label_binarize
import config

def plot_learning_curves(
    train_losses: List[float], 
    val_losses: List[float], 
    train_accs: List[float], 
    val_accs: List[float],
    save_path: str = os.path.join(config.OUTPUTS_DIR, "learning_curves.png")
) -> None:
    """Plots and saves the training & validation loss and accuracy curves side by side."""
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # 1. Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-o', label='Training Loss')
    plt.plot(epochs, val_losses, 'r-s', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 2. Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-o', label='Training Accuracy')
    plt.plot(epochs, val_accs, 'r-s', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logging.info(f"Saved learning curves plot to {save_path}")

def plot_confusion_matrix(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    classes: List[str] = config.CLASSES,
    save_path: str = os.path.join(config.OUTPUTS_DIR, "confusion_matrix.png")
) -> None:
    """Computes, displays, and saves a styled Confusion Matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    # Custom colored matrix visualization
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes, 
        yticklabels=classes,
        title='Confusion Matrix',
        ylabel='True Label',
        xlabel='Predicted Label'
    )
    
    # Rotate the tick labels and set their alignment
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Loop over data dimensions and create text annotations
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], fmt),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )
            
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logging.info(f"Saved confusion matrix to {save_path}")

def plot_roc_curve(
    y_true: np.ndarray, 
    y_scores: np.ndarray, 
    classes: List[str] = config.CLASSES,
    save_path: str = os.path.join(config.OUTPUTS_DIR, "roc_curve.png")
) -> None:
    """Plots and saves the multi-class ROC curve under a One-vs-Rest configuration."""
    n_classes = len(classes)
    
    # Binarize inputs for multi-class ROC plotting
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    
    plt.figure(figsize=(9, 7))
    
    # Check if we only have one class represented (should not happen in testing)
    if y_true_bin.shape[1] == 1:
        # Fallback binary case
        fpr, tpr, _ = roc_curve(y_true, y_scores[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    else:
        # Multi-class case
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'ROC of {classes[i]} (AUC = {roc_auc:.2f})')
            
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    
    plt.savefig(save_path, dpi=150)
    plt.close()
    logging.info(f"Saved ROC curve plot to {save_path}")

def generate_classification_report(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    classes: List[str] = config.CLASSES,
    save_path: str = os.path.join(config.OUTPUTS_DIR, "classification_report.txt")
) -> Dict[str, Any]:
    """Generates standard classification metrics and writes them to a file."""
    # Calculate global metrics
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    accuracy = np.mean(y_true == y_pred)
    
    report_str = classification_report(y_true, y_pred, target_names=classes)
    
    with open(save_path, "w") as f:
        f.write("=== ACTION RECOGNITION CLASSIFICATION REPORT ===\n\n")
        f.write(f"Global Accuracy: {accuracy:.4f}\n")
        f.write(f"Weighted Precision: {precision:.4f}\n")
        f.write(f"Weighted Recall: {recall:.4f}\n")
        f.write(f"Weighted F1 Score: {f1:.4f}\n\n")
        f.write("Detailed Breakdown:\n")
        f.write(report_str)
        
    logging.info(f"Saved classification report text file to {save_path}")
    print("\n=== CLASSIFICATION REPORT ===")
    print(report_str)
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
