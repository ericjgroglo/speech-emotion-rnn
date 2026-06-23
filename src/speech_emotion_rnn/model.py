"""Stacked-LSTM model definition for speech emotion recognition.

Architecture (input -> LSTM -> LSTM -> LSTM -> Dense -> softmax):

* Two LSTM layers of 256 units return full sequences so the network can learn
  hierarchical temporal features (the first layer captures low-level cues such
  as pitch and loudness; the second captures higher-level cues such as speech
  rate and intonation contour).
* A third LSTM layer of 128 units returns only the final hidden state, a
  summary vector for the whole clip.
* Dropout (0.3) and batch normalisation follow the recurrent layers to reduce
  overfitting and stabilise training.
* A dense softmax layer produces the per-emotion probability distribution.
"""

from __future__ import annotations

from typing import Tuple

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout,
    BatchNormalization,
)


def build_model(
    input_shape: Tuple[int, int],
    n_classes: int,
    dropout_rate: float = 0.3,
) -> Sequential:
    """Build and compile the stacked-LSTM classifier.

    Parameters
    ----------
    input_shape : tuple of int
        ``(timesteps, features)`` of a single MFCC sequence.
    n_classes : int
        Number of emotion categories to predict.
    dropout_rate : float, optional
        Fraction of activations to drop after each recurrent layer.

    Returns
    -------
    tensorflow.keras.models.Sequential
        A compiled model ready for ``fit``.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(256, return_sequences=True),
            Dropout(dropout_rate),
            BatchNormalization(),
            LSTM(256, return_sequences=True),
            Dropout(dropout_rate),
            BatchNormalization(),
            LSTM(128, return_sequences=False),
            Dropout(dropout_rate),
            Dense(n_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
