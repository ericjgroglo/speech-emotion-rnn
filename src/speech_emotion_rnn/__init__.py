"""Speech Emotion Recognition with a recurrent neural network (LSTM).

This package classifies the emotional content of speech recordings from the
RAVDESS dataset using Mel-frequency cepstral coefficients (MFCCs) as input to a
stacked LSTM network.

Modules
-------
features : audio augmentation and MFCC feature extraction.
data     : loading and preprocessing the RAVDESS dataset.
model    : construction of the stacked-LSTM Keras model.
train    : end-to-end training command-line entry point.
evaluate : metrics and figure generation.
"""

from .features import add_noise, time_shift, extract_mfcc_features
from .data import EMOTION_MAP, load_ravdess
from .model import build_model

__all__ = [
    "add_noise",
    "time_shift",
    "extract_mfcc_features",
    "EMOTION_MAP",
    "load_ravdess",
    "build_model",
]

__version__ = "1.0.0"
