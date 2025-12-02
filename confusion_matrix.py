import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import string


def build_detailed_confusion_matrix(y_true, y_pred, class_names=None, save_prefix='confusion_matrix'):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Кількість'})
    plt.title('Матриця плутанини (кількість)', fontsize=14, fontweight='bold')
    plt.xlabel('Передбачені значення')
    plt.ylabel('Справжні значення')
    plt.tight_layout()
    path_count = f'{save_prefix}_count.png'
    plt.savefig(path_count, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Confusion matrix saved on: {path_count}")

    
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.0%', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Відсоток'})
    plt.title('Матриця плутанини (нормалізована)', fontsize=14, fontweight='bold')
    plt.xlabel('Передбачені значення')
    plt.ylabel('Справжні значення')
    plt.tight_layout()
    path_norm = f'{save_prefix}_normalized.png'
    plt.savefig(path_norm, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Normalized confusion matrix saved on: {path_norm}")

    
    cm_errors = cm.copy().astype(float)
    np.fill_diagonal(cm_errors, 0)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_errors, annot=True, fmt='.0f', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Кількість помилок'})
    plt.title('Матриця плутанини (тільки неправильні)', fontsize=14, fontweight='bold')
    plt.xlabel('Передбачені значення')
    plt.ylabel('Справжні значення')
    plt.tight_layout()
    path_err = f'{save_prefix}_errors.png'
    plt.savefig(path_err, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Error matrix saved on: {path_err}")

    return cm


def build_per_class_metrics(cm, class_names=None, save_path='per_class_metrics.png'):
    if class_names is None:
        class_names = list(string.ascii_uppercase)
    collors = ['green', 'blue', 'orange', 'red']
    metrics = []
    for i in range(len(class_names)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0

        metrics.append({
            'Клас': class_names[i],
            'Точність (Precision)': precision,
            'Повнота (Recall)': recall,
            'F1-міра': f1,
            'Точність класу': accuracy
        })

    df_metrics = pd.DataFrame(metrics)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    metrics_to_plot = ['Точність (Precision)', 'Повнота (Recall)', 'F1-міра', 'Точність класу']
    i = 0
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]
        bars = ax.bar(df_metrics['Клас'], df_metrics[metric], color=collors[i], alpha=0.7)
        ax.set_title(metric, fontsize=12, fontweight='bold')
        ax.set_xlabel('Клас')
        ax.set_ylabel('Значення')
        ax.set_ylim([0, 1.05])
        ax.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        i += 1

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Per class metrics saved on: {save_path}")

    return df_metrics


def print_classification_report(y_true, y_pred, class_names=None):
    if class_names is None:
        class_names = list(string.ascii_uppercase)

    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\n" + "="*60)
    print("DETAILED CLASSIFICATION REPORT!")
    print(report)
    print("="*60)
    return report
