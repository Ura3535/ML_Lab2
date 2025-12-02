import matplotlib.pyplot as plt
import numpy as np


def plot_accuracy_trend(history, save_path='accuracy_trend.png'):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(history.history['accuracy']) + 1)
    
    axes[0].plot(epochs, history.history['accuracy'], 'b-o', 
                 label='Точність навчання', linewidth=2, markersize=6)
    axes[0].plot(epochs, history.history['val_accuracy'], 'r-s', 
                 label='Точність валідації', linewidth=2, markersize=6)
    axes[0].set_title('Тренд точності під час навчання', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Епоха', fontsize=12)
    axes[0].set_ylabel('Точність', fontsize=12)
    axes[0].legend(loc='lower right', fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])
    
    axes[1].plot(epochs, history.history['loss'], 'b-o', 
                 label='Втрати навчання', linewidth=2, markersize=6)
    axes[1].plot(epochs, history.history['val_loss'], 'r-s', 
                 label='Втрати валідації', linewidth=2, markersize=6)
    axes[1].set_title('Тренд втрат під час навчання', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Епоха', fontsize=12)
    axes[1].set_ylabel('Втрати', fontsize=12)
    axes[1].legend(loc='upper right', fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Accuracy trend saved on: {save_path}")
    plt.show()


def plot_accuracy_comparison(train_acc, val_acc, test_acc, save_path='accuracy_comparison.png'):
    categories = ['Навчальний\nнабір', 'Валідаційний\nнабір', 'Тестовий\nнабір']
    accuracies = [train_acc, val_acc, test_acc]
    colors = ['red', 'yellow', 'green']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(categories, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    ax.set_title('Порівняння точності на різних наборах даних', 
                 fontsize=14, fontweight='bold')
    ax.set_ylabel('Точність', fontsize=12)
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Accuracy comparison saved on: {save_path}")
    plt.show()

