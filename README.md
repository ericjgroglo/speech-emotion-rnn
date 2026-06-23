# Classifying Emotion from Speech with a Recurrent Neural Network

A stacked **LSTM** recurrent neural network that classifies the emotional content of
human speech. Audio from the [RAVDESS](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)
dataset is converted into **Mel-frequency cepstral coefficients (MFCCs)** and fed to the
network, which learns the temporal acoustic patterns that distinguish eight emotions.

The model reaches a **test accuracy of 75.4%** on an eight-way classification task — well
above the 12.5% chance level.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

> This project was completed for **NEUR122: Coding the Brain** at Pomona College
> (Department of Neuroscience). It frames an LSTM as a simplified computational analogue
> of how the nervous system integrates acoustic cues over time to interpret emotion in
> speech.

---

## Motivation

Humans rely heavily on emotional signals in speech to communicate. Although interpreting
those signals feels effortless, the underlying computation is complex: emotion is conveyed
through many acoustic features at once — frequency range, intensity range, and rate of
articulation, among others (Scherer et al., 2003). Because emotion unfolds *over time*, a
recurrent architecture is a natural fit: an LSTM carries information from earlier frames
forward, so each moment of speech is interpreted in the context of what came before. This
project asks a simple question: **can a recurrent neural network accurately detect the
emotional content of human speech?**

---

## Results

| Metric | Value |
|---|---|
| Test accuracy | **75.4%** |
| Weighted precision | 76.3% |
| Weighted recall | 75.4% |
| Weighted F1 score | 75.4% |
| Average validation accuracy (across epochs) | 60.5% |
| Chance (8-way) | 12.5% |

**Training curves.** Accuracy rises fastest in the first ~20 epochs, then climbs gradually;
validation accuracy begins to diverge from training around epoch 50, indicating moderate
overfitting.

| Accuracy | Loss |
|---|---|
| ![Accuracy curve](results/accuracy.png) | ![Loss curve](results/loss.png) |

**Confusion matrix.** High-arousal emotions (*angry*, *fearful*, *disgust*) are recognised
most reliably because they carry more distinctive acoustic signatures. Low-arousal emotions
(*neutral*, *calm*, *sad*) are confused more often — for example, *sad* is frequently
predicted as *calm*. These patterns are consistent with prior speech-emotion-recognition
work (El Ayadi et al., 2011).

<p align="center">
  <img src="results/confusion_matrix.png" alt="Confusion matrix" width="600">
</p>

---

## How it works

```
RAVDESS .wav  ─►  MFCC (40 coeffs/frame)  ─►  zero-pad  ─►  LSTM stack  ─►  softmax  ─►  emotion
```

1. **Feature extraction.** Each clip is loaded with `librosa` and converted to 40 MFCC
   coefficients per frame. MFCCs compress the signal into coefficients that capture
   vocal-tract characteristics, approximating the information extracted by the human ear
   (Abdul & Al-Talabani, 2022).
2. **Augmentation.** Each clip is augmented three ways — additive noise, a bounded random
   time shift (±20% of clip length), and a time stretch (rate 1.1) — quadrupling the
   training set.
3. **Padding.** Variable-length MFCC sequences are zero-padded to a common length so they
   form a uniform `(samples, timesteps, features)` tensor.
4. **Model.** A three-layer LSTM (256 → 256 → 128 units) with dropout (0.3) and batch
   normalisation after each recurrent layer, ending in a softmax dense layer over the eight
   emotions. Trained with the Adam optimizer and categorical cross-entropy loss.

### Architecture

![Model architecture](docs/figures/architecture.png)

The first two LSTM layers return full sequences so the network learns hierarchical temporal
features — low-level cues such as pitch and loudness first, then higher-level cues such as
speech rate and intonation contour. The final LSTM returns only its last hidden state, a
summary vector for the whole clip.

---

## Dataset

This project uses the **Ryerson Audio-Visual Database of Emotional Speech and Song
(RAVDESS)** (Livingstone & Russo, 2018): 1,440 speech recordings from 24 actors (12 male,
12 female), each vocalising two lexically matched statements across eight emotions —
*neutral, calm, happy, sad, angry, fearful, disgust, surprised*.

The dataset is **not redistributed in this repository.** Download it and arrange it with one
sub-folder per actor (the default layout):

```
data/RAVDESS/
├── Actor_01/
│   ├── 03-01-01-01-01-01-01.wav
│   └── ...
├── Actor_02/
└── ...
```

RAVDESS filenames encode metadata as `MM-EE-LL-II-JJ-OO-AA.wav`; the loader uses the second
field (`EE`) as the emotion label.

> ⚠️ **Licensing:** RAVDESS is distributed under **CC BY-NC-SA 4.0** (non-commercial,
> share-alike). The MIT license in this repository covers the **code only**, not the data.

---

## Installation

```bash
git clone https://github.com/ericjgroglo/speech-emotion-rnn.git
cd speech-emotion-rnn

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
# (optional) install as a package so `python -m speech_emotion_rnn.train` works anywhere:
pip install -e .
```

A GPU is strongly recommended — the LSTM stack trains slowly on CPU.

---

## Usage

### Option 1 — Notebook (great for exploration / Colab)

Open [`notebooks/speech_emotion_rnn.ipynb`](notebooks/speech_emotion_rnn.ipynb), set
`DATA_PATH` to your RAVDESS folder, and run all cells. On Colab, enable a GPU runtime
(*Runtime → Change runtime type → GPU*).

### Option 2 — Command line

```bash
python -m speech_emotion_rnn.train \
    --data-path data/RAVDESS \
    --epochs 100 \
    --batch-size 64 \
    --output-dir results
```

Useful flags:

| Flag | Default | Description |
|---|---|---|
| `--data-path` | *(required)* | Path to RAVDESS (one folder per actor). |
| `--epochs` | `100` | Training epochs. |
| `--batch-size` | `64` | Mini-batch size. |
| `--no-augment` | off | Disable augmentation — much faster, lower accuracy. |
| `--output-dir` | `results` | Where figures and the trained model are saved. |

Training writes `accuracy.png`, `loss.png`, `confusion_matrix.png`, and
`speech_emotion_rnn.keras` to the output directory.

---

## Project structure

```
speech-emotion-rnn/
├── README.md
├── LICENSE                     # MIT (code only)
├── requirements.txt
├── pyproject.toml              # installable package + `train-emotion-rnn` entry point
├── CITATION.cff
├── .gitignore
├── notebooks/
│   └── speech_emotion_rnn.ipynb
├── src/speech_emotion_rnn/
│   ├── __init__.py
│   ├── features.py             # augmentation + MFCC extraction
│   ├── data.py                 # RAVDESS loader / preprocessing
│   ├── model.py                # stacked-LSTM definition
│   ├── evaluate.py             # metrics + figure generation
│   └── train.py                # CLI entry point
├── results/                    # generated figures
└── docs/
    ├── Project_Report.docx     # full written report
    ├── Presentation.pptx       # accompanying slides
    ├── references.bib
    └── figures/
```

---

## Limitations & future work

The model overfits moderately and struggles to separate low-arousal emotions — partly
because RAVDESS varies the delivery of those emotions less than high-arousal ones (El Ayadi
et al., 2011). A natural extension is **multimodal** emotion recognition: adding a CNN
branch over facial expressions so the model integrates visual and acoustic cues, much as the
brain matches sensory inputs into a shared emotional context (Scherer et al., 2003). Humans
themselves misread emotion from audio alone, so audio-only performance has a real ceiling.

---

## Acknowledgements

The model framework follows the Kaggle notebook *RNN model for audio sentiment analysis* by
**msshaikh05**, originally built for the TESS dataset. The main adaptations here are the
RAVDESS filename-based labelling scheme, a revised augmentation pipeline, and a modular,
documented re-implementation. RNN background draws on Amidi & Amidi's Stanford CS-230
*Recurrent Neural Network Cheatsheet*.

## Citation

If you reference this work, please cite it via [`CITATION.cff`](CITATION.cff). Full academic
references are in [`docs/references.bib`](docs/references.bib).

Key sources:

- Livingstone, S. R., & Russo, F. A. (2018). *RAVDESS Emotional Speech Audio* [Data set]. Kaggle. (CC BY-NC-SA 4.0)
- Abdul, Z. K., & Al-Talabani, A. K. (2022). Mel frequency cepstral coefficient and its applications: A review. *IEEE Access, 10*, 122136–122158.
- El Ayadi, M., Kamel, M. S., & Karray, F. (2011). Survey on speech emotion recognition. *Pattern Recognition, 44*(3), 572–587.
- McFee, B., et al. (2015). librosa: Audio and music signal analysis in Python. *Proc. 14th Python in Science Conf.*, 18–25.
- Scherer, K. R., Johnstone, T., & Klasmeyer, G. (2003). Vocal expression of emotion. In *Handbook of Affective Sciences* (pp. 433–456). Oxford University Press.
- Casale, S., et al. (2008). Speech emotion classification using machine learning algorithms. *IEEE ICSC 2008*, 158–165.

## License

Code: [MIT](LICENSE). Dataset (RAVDESS): CC BY-NC-SA 4.0, held by its original authors.
