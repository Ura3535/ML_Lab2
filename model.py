import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import numpy as np
import gzip

def load_idx(filename):
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data

def load_emnist_data(dataset='letters'):
    path = "./emnist/"

    train_images = load_idx(f"{path}emnist-{dataset}-train-images-idx3-ubyte.gz")
    train_labels = load_idx(f"{path}emnist-{dataset}-train-labels-idx1-ubyte.gz")
    test_images  = load_idx(f"{path}emnist-{dataset}-test-images-idx3-ubyte.gz")
    test_labels  = load_idx(f"{path}emnist-{dataset}-test-labels-idx1-ubyte.gz")

    train_images = train_images[16:].reshape(-1, 28, 28).astype("float32")
    test_images  = test_images[16:].reshape(-1, 28, 28).astype("float32")
    train_labels = train_labels[8:]
    test_labels  = test_labels[8:]
    
    train_images /= 255
    test_images /= 255

    train_images = np.transpose(train_images[:, ::-1, :], (0,1,2))
    test_images  = np.transpose(test_images[:, ::-1, :], (0,1,2))

    train_images = np.expand_dims(train_images, -1)
    test_images  = np.expand_dims(test_images, -1)

    return train_images, test_images, train_labels, test_labels


def build_model(num_classes):
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_model(model, X_train, y_train_categorical, X_val, y_val_categorical, 
                epochs=10, batch_size=128):
    history = model.fit(
        X_train, y_train_categorical,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val_categorical),
        verbose=1
    )
    
    return history, model

def predict_and_evaluate(model, X_test, y_test, num_classes):
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    eval_result = model.evaluate(
        X_test, 
        keras.utils.to_categorical(y_test, num_classes),
        verbose=0
    )
    
    test_accuracy = float(eval_result[1]) if isinstance(eval_result, (list, tuple, np.ndarray)) else float(eval_result)
    
    return y_pred, test_accuracy

