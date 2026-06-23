"""Loading and preprocessing of the RAVDESS emotional-speech dataset.

The RAVDESS files are named with the pattern
``MM-EE-LL-II-JJ-OO-AA.wav`` where each two-digit code describes one attribute
of the clip (modality, emotion, intensity, statement, repetition, actor, ...).
Only the emotion code (``EE``) is needed for this task; the loader extracts it,
builds MFCC features, optionally augments each clip, and returns padded arrays
ready for training.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import librosa
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

from .features import add_noise, time_shift, extract_mfcc_features

# RAVDESS encodes emotion as the second field of the filename.
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def load_ravdess(
    dataset_path: str,
    augment: bool = True,
) -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """Load RAVDESS audio, extract MFCC features, and one-hot encode labels.

    The dataset is expected to be organised as one sub-folder per actor, each
    containing that actor's ``.wav`` files (the default RAVDESS layout).

    Parameters
    ----------
    dataset_path : str
        Path to the directory containing the per-actor folders.
    augment : bool, optional
        If ``True`` (default), each clip yields three additional augmented
        copies (additive noise, time shift, time stretch), quadrupling the
        number of training samples. Set to ``False`` for a much faster run.

    Returns
    -------
    X : np.ndarray
        Zero-padded MFCC features of shape ``(n_samples, max_len, n_mfcc)``.
    y : np.ndarray
        One-hot encoded emotion labels of shape ``(n_samples, n_classes)``.
    label_encoder : LabelEncoder
        Fitted encoder mapping integer indices back to emotion names.
    """
    features = []  # MFCC matrix for each clip (and its augmentations)
    labels = []    # corresponding emotion label for each entry

    for actor in os.listdir(dataset_path):
        actor_path = os.path.join(dataset_path, actor)
        if not os.path.isdir(actor_path):
            continue  # skip .DS_Store and any non-directory entries

        for file in os.listdir(actor_path):
            if not file.endswith(".wav"):
                continue

            file_path = os.path.join(actor_path, file)

            # Emotion code is the second hyphen-delimited field of the filename.
            parts = file.split("-")
            emotion_code = parts[2]
            emotion_label = EMOTION_MAP.get(emotion_code)
            if emotion_label is None:
                continue  # skip files with unexpected names

            # Load the waveform (sr=None preserves the native sampling rate).
            y, sr = librosa.load(file_path, sr=None)

            # Original clip -> MFCC features.
            features.append(extract_mfcc_features(y, sr))
            labels.append(emotion_label)

            if augment:
                # Additive noise.
                features.append(extract_mfcc_features(add_noise(y), sr))
                # Random time shift.
                features.append(extract_mfcc_features(time_shift(y), sr))
                # Time stretch (slightly faster playback).
                y_stretched = librosa.effects.time_stretch(y, rate=1.1)
                features.append(extract_mfcc_features(y_stretched, sr))
                # Each augmented copy keeps the original emotion label.
                labels.extend([emotion_label] * 3)

    # Encode string labels as integers, then one-hot vectors for training.
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)
    y = to_categorical(labels_encoded)

    # MFCC sequences vary in length; zero-pad them all to the longest.
    max_len = max(m.shape[0] for m in features)
    features_padded = [
        np.pad(m, ((0, max_len - m.shape[0]), (0, 0)), mode="constant")
        for m in features
    ]

    X = np.array(features_padded)
    return X, y, label_encoder
