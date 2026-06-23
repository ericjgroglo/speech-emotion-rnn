"""Command-line entry point: train and evaluate the speech-emotion RNN.

Example
-------
    python -m speech_emotion_rnn.train \\
        --data-path /path/to/RAVDESS \\
        --epochs 100 \\
        --batch-size 64 \\
        --output-dir results
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from .data import load_ravdess
from .model import build_model
from .evaluate import compute_metrics, plot_history, plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an LSTM to classify emotion from RAVDESS speech.",
    )
    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to the RAVDESS dataset (one sub-folder per actor).",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable data augmentation (much faster, lower accuracy).",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory for saved figures and the trained model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load and preprocess the data.
    X, y, label_encoder = load_ravdess(args.data_path, augment=not args.no_augment)
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Classes: {label_encoder.classes_}")

    # 2. Stratified train/test split (on integer labels, then back to one-hot).
    y_int = np.argmax(y, axis=1)
    X_train, X_test, y_train_int, y_test_int = train_test_split(
        X,
        y_int,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y_int,
    )
    y_train = to_categorical(y_train_int, num_classes=y.shape[1])
    y_test = to_categorical(y_test_int, num_classes=y.shape[1])

    # 3. Build and train the model.
    model = build_model(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        n_classes=y_train.shape[1],
    )
    model.summary()
    history = model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test, y_test),
    )

    # 4. Predict and evaluate (batched prediction avoids memory spikes).
    y_pred = model.predict(X_test, batch_size=args.batch_size)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_test_classes = np.argmax(y_test, axis=1)

    metrics = compute_metrics(y_test_classes, y_pred_classes)
    avg_val_accuracy = float(np.mean(history.history["val_accuracy"]))

    print(f"\nTest Accuracy:      {metrics['accuracy']:.4f}")
    print(f"Weighted Precision: {metrics['precision']:.4f}")
    print(f"Weighted Recall:    {metrics['recall']:.4f}")
    print(f"Weighted F1 Score:  {metrics['f1']:.4f}")
    print(f"Avg Val Accuracy:   {avg_val_accuracy:.4f}")

    # 5. Save figures and the trained model.
    plot_history(history, args.output_dir)
    plot_confusion_matrix(
        y_test_classes, y_pred_classes, label_encoder.classes_, args.output_dir
    )
    model.save(os.path.join(args.output_dir, "speech_emotion_rnn.keras"))
    print(f"\nFigures and model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
