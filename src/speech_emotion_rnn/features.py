"""Audio augmentation and MFCC feature extraction.

These helpers turn a raw waveform into the time-series of Mel-frequency
cepstral coefficients (MFCCs) that the recurrent network consumes, and provide
the augmentations used to expand the training set.
"""

from __future__ import annotations

import random

import numpy as np
import librosa


def add_noise(y: np.ndarray, noise_factor: float = 0.02) -> np.ndarray:
    """Add Gaussian background noise to a waveform.

    Parameters
    ----------
    y : np.ndarray
        1-D audio waveform.
    noise_factor : float, optional
        Standard-deviation scaling of the additive noise. A value of 0.02 is
        used here (higher than the 0.005 found in some reference notebooks),
        as the larger factor is more representative of real recording noise.

    Returns
    -------
    np.ndarray
        The waveform with additive noise.
    """
    return y + noise_factor * np.random.randn(len(y))


def time_shift(y: np.ndarray, shift_max: float = 0.2) -> np.ndarray:
    """Circularly shift a waveform in time by a random offset.

    The shift is bounded to +/- ``shift_max`` of the clip length (default 20%).
    Bounding the shift matters here because RAVDESS clips are not
    length-normalised and run up to ~4 seconds, so an unbounded integer shift
    can corrupt the temporal structure.

    Parameters
    ----------
    y : np.ndarray
        1-D audio waveform.
    shift_max : float, optional
        Maximum fraction of the clip length to shift by.

    Returns
    -------
    np.ndarray
        The time-shifted waveform.
    """
    shift = int(random.uniform(-shift_max, shift_max) * len(y))
    return np.roll(y, shift)


def extract_mfcc_features(y: np.ndarray, sr: int, n_mfcc: int = 40) -> np.ndarray:
    """Compute MFCC features for a waveform.

    MFCCs compress the signal into coefficients that capture the vocal-tract
    characteristics of the audio, approximating the information extracted by
    the human ear.

    Parameters
    ----------
    y : np.ndarray
        1-D audio waveform.
    sr : int
        Sampling rate of ``y``.
    n_mfcc : int, optional
        Number of MFCC coefficients to compute per frame (default 40).

    Returns
    -------
    np.ndarray
        MFCC matrix transposed to shape ``(time_steps, n_mfcc)`` so it matches
        the ``(sequence_length, feature_dim)`` layout the RNN expects.
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc.T
