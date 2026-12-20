# deep-learning-and-cnns
# Traffic Sign Classifier (PyTorch CNN on GTSRB)

A convolutional neural network built with PyTorch to classify traffic signs from the
[German Traffic Sign Recognition Benchmark (GTSRB)](https://benchmark.ini.rub.de/gtsrb_dataset.html).
Week 4 assignment: Deep Learning & CNNs.

## Overview

This project covers the full deep learning workflow:

- Loading and preprocessing images with PyTorch `Dataset` and `DataLoader`
- Defining a CNN architecture from scratch
- Training with a cross-entropy loss and tracking training/validation loss
- Evaluating the model with accuracy, a confusion matrix and per-class metrics

## Dataset

- **GTSRB**: 43 traffic sign classes, 50,000+ images
- Images are resized to `TODO x TODO` and normalized
- Split: `TODO` train / `TODO` validation / official test set

## Project Structure

```
.
├── README.md
├── requirements.txt
├── train.py              # training loop
├── model.py              # CNN architecture
├── dataset.py            # Dataset / DataLoader code
├── evaluate.py           # metrics and plots
├── assets/               # curves and plots embedded below
│   ├── loss_curves.png
│   ├── accuracy_curves.png
│   └── confusion_matrix.png
└── notebooks/            # optional exploration
```

> Update this tree to match your actual files.

## Setup

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv
venv\Scripts\activate        # Windows (use `source venv/bin/activate` on macOS/Linux)
pip install -r requirements.txt
```

Main dependencies: `torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`.

## Usage

Train the model:

```bash
python train.py --epochs 30 --batch-size 64 --lr 1e-3
```

Evaluate on the test set:

```bash
python evaluate.py --weights best_model.pth
```

## Model Architecture

| Layer | Details |
|-------|---------|
| Conv Block 1 | `TODO` (e.g. Conv 3→32, BatchNorm, ReLU, MaxPool) |
| Conv Block 2 | `TODO` |
| Conv Block 3 | `TODO` |
| Fully Connected | `TODO`, Dropout |
| Output | 43 classes |

## Training Details

- **Loss:** Cross-entropy
- **Optimizer:** `TODO` (e.g. Adam, lr = 1e-3)
- **Epochs:** `TODO`
- **Batch size:** `TODO`
- **Augmentation:** `TODO` (e.g. random rotation, color jitter)
- **Hardware:** `TODO` (CPU / GPU)

## Results

### Training and Validation Loss

![Loss curves](assets/loss_curves.png)

### Accuracy

![Accuracy curves](assets/accuracy_curves.png)

### Confusion Matrix

![Confusion matrix](assets/confusion_matrix.png)

### Final Metrics

| Metric | Value |
|--------|-------|
| Train accuracy | `TODO` |
| Validation accuracy | `TODO` |
| Test accuracy | `TODO` |
| Macro F1-score | `TODO` |

### Observations

- `TODO`: how the training and validation curves behave (overfitting? convergence?)
- `TODO`: which classes are most often confused and why
- `TODO`: what you would try next to improve results

## Reproducibility

Random seeds are fixed in `train.py` (`seed = TODO`) so results can be reproduced.

## Acknowledgements

- Stallkamp et al., *The German Traffic Sign Recognition Benchmark*
- PyTorch documentation and tutorials
