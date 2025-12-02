import os
import string
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from model import build_model, train_model, predict_and_evaluate, load_emnist_data
from confusion_matrix import build_detailed_confusion_matrix, build_per_class_metrics, print_classification_report
from accuracy_trend import plot_accuracy_trend, plot_accuracy_comparison
from error_analysis import visualize_common_errors, plot_error_statistics


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def main():
    results_dir = "results"
    ensure_dir(results_dir)

    print(f"\n[1/6] Data loading EMNIST {results_dir}...")
    X_train, X_test, y_train, y_test = load_emnist_data('letters')
    print(f"Training set: {X_train.shape[0]} imgs")
    print(f"Test set: {X_test.shape[0]} imgs")

    class_names = list(string.ascii_uppercase)  # ['A', 'B', ..., 'Z']
    num_classes = len(class_names)

    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )

    #EMNIST Letters 1-26 → 0-25
    y_train_split = y_train_split.copy() - 1
    y_val_split   = y_val_split.copy() - 1
    y_test        = y_test.copy() - 1

    y_train_split_categorical = to_categorical(y_train_split, num_classes)
    y_val_split_categorical   = to_categorical(y_val_split, num_classes)

    print("\n[2/6] Building model...")
    model = build_model(num_classes)
    model.summary()

    print("\nStart training...")
    history, trained_model = train_model(
        model,
        X_train_split, y_train_split_categorical,
        X_val_split, y_val_split_categorical,
        epochs=6,
        batch_size=128
    )

    print("\n[3/6] Getting predictions...")
    y_pred, test_accuracy = predict_and_evaluate(
        trained_model, X_test, y_test, num_classes
    )

    print("\n[4/6] Build detailed confusion matrix...")
    cm = build_detailed_confusion_matrix(
        y_test, y_pred, class_names, save_prefix=os.path.join(results_dir, 'confusion_matrix')
    )

    build_per_class_metrics(cm, class_names, save_path=os.path.join(results_dir, 'accuracy_comparison.png'))
    print_classification_report(y_test, y_pred, class_names)

    print("\n[5/6] Plot accuracy trend...")
    plot_accuracy_trend(history, save_path=os.path.join(results_dir, 'accuracy_trend.png'))

    train_accuracy = history.history['accuracy'][-1]
    val_accuracy   = history.history['val_accuracy'][-1]
    plot_accuracy_comparison(
        train_accuracy, val_accuracy, test_accuracy,
        save_path=os.path.join(results_dir, 'accuracy_comparison.png')
    )

    print("\n[6/6] Visualize common errors...")
    visualize_common_errors(
        y_test, y_pred, X_test, n_examples=5,
        class_names=class_names, save_path=os.path.join(results_dir, 'common_errors.png')
    )
    plot_error_statistics(
        y_test, y_pred,
        class_names=class_names,
        save_path=os.path.join(results_dir, 'error_statistics.png')
    )

    print("\n" + "="*70)
    print("THE END!")
    print("="*70)
    print(f"\nAll resoults in: {results_dir}")
    print("="*70)


if __name__ == "__main__":
    main()
