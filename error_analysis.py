import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

def visualize_common_errors(y_true, y_pred, X_test, n_examples=5,
                            class_names=None, save_path='results/common_errors.png'):
    if class_names is None:
        class_names = [str(i) for i in range(26)]

    if len(X_test.shape) == 4:  
        X_test_display = X_test.squeeze()
    else:
        X_test_display = X_test

    error_dict = defaultdict(list)
    
    for i in range(len(y_true)):
        if y_true[i] != y_pred[i]:
            error_dict[(y_true[i], y_pred[i])].append(i)
    
    sorted_errors = sorted(error_dict.items(), key=lambda x: len(x[1]), reverse=True)
    top_errors = sorted_errors[:8]  

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(len(top_errors), n_examples, hspace=0.3, wspace=0.2)

    for row, ((true_label, pred_label), indices) in enumerate(top_errors):
        examples = indices[:n_examples]
        true_char = class_names[true_label]
        pred_char = class_names[pred_label]

        for col, idx in enumerate(examples):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(X_test_display[idx], cmap='gray')
            ax.set_title(f'{true_char}(not {pred_char})', 
                        fontsize=10, fontweight='bold',
                        color='red')
            ax.axis('off')
        
        for i in range(len(examples), n_examples):
            ax = fig.add_subplot(gs[row, i])
            ax.axis('off')

    fig.suptitle('Найпоширеніші помилки розпізнавання', fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Common errors saved on: {save_path}")
    plt.show()

def plot_error_statistics(y_true, y_pred, class_names=None, save_path='results/error_statistics.png'):
    if class_names is None:
        class_names = [str(i) for i in range(len(set(y_true)))]

    errors_by_class = defaultdict(int)
    correct_by_class = defaultdict(int)
    
    for true, pred in zip(y_true, y_pred):
        if true == pred:
            correct_by_class[true] += 1
        else:
            errors_by_class[true] += 1
    
    classes = sorted(set(y_true))
    total_counts = [errors_by_class[c] + correct_by_class[c] for c in classes]
    error_rates = [errors_by_class[c] / total_counts[i] * 100 
                   if total_counts[i] > 0 else 0 
                   for i, c in enumerate(classes)]
    
    class_labels = [class_names[c] for c in classes]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    ax.bar(class_labels, error_rates, color='coral', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Буква', fontsize=12)
    ax.set_ylabel('Відсоток помилок (%)', fontsize=12)
    ax.set_title('Відсоток помилок по класах', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    for i, rate in enumerate(error_rates):
        ax.text(i, rate, f'{rate:.2f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Error statistics saved on: {save_path}")
    plt.show()
