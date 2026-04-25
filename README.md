# 😊 Facial Expression Recognition with PyTorch

A deep learning project that classifies human facial expressions into **7 emotion categories** using a fine-tuned **EfficientNet-B0** model built with PyTorch and the `timm` library.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Training Pipeline](#training-pipeline)
- [Results & Inference](#results--inference)
- [References](#references)

---

## Overview

This project tackles the **Facial Expression Recognition (FER)** problem — detecting emotions from facial images. It leverages **Transfer Learning** using a pretrained EfficientNet-B0 backbone and fine-tunes it on a 7-class emotion dataset.

### Emotion Classes
| Index | Emotion  |
|-------|----------|
| 0     | Angry    |
| 1     | Disgust  |
| 2     | Fear     |
| 3     | Happy    |
| 4     | Neutral  |
| 5     | Sad      |
| 6     | Surprise |

---

## Dataset

- **Source:** [Facial-Expression-Dataset on GitHub](https://github.com/parth1620/Facial-Expression-Dataset)
- Organized in `ImageFolder` format (one subdirectory per class)
- Split into **train** and **validation** sets

```
Facial-Expression-Dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── validation/
    ├── angry/
    ├── ...
    └── surprise/
```

---

## Project Structure

```
├── Facial_Expression_Recognition_with_PyTorch.ipynb  # Main notebook
├── best.weights.pt                                    # Saved best model weights
└── README.md                                          # This file
```

---

## Tech Stack

| Library       | Purpose                                  |
|---------------|------------------------------------------|
| PyTorch       | Deep learning framework                  |
| timm          | Pretrained model zoo (EfficientNet-B0)   |
| torchvision   | Dataset loading & image transforms       |
| NumPy         | Numerical operations                     |
| Matplotlib    | Visualization                            |
| tqdm          | Training progress bars                   |

---

## Model Architecture

```python
class FaceModel(nn.Module):
    def __init__(self):
        super(FaceModel, self).__init__()
        self.eff_not = timm.create_model(
            'efficientnet_b0',
            pretrained=True,
            num_classes=7          # 7 emotion classes
        )

    def forward(self, images, labels=None):
        logits = self.eff_not(images)
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
            return logits, loss
        return logits
```

- **Backbone:** EfficientNet-B0 (pretrained on ImageNet)
- **Head:** Replaced final FC layer → 7-class output
- **Loss Function:** Cross-Entropy Loss
- **Optimizer:** Adam (lr = 0.001)

---

## Installation

### 1. Clone the dataset repository

```bash
git clone https://github.com/parth1620/Facial-Expression-Dataset.git
```

### 2. Install dependencies

```bash
pip install torch torchvision
pip install timm
pip install -U git+https://github.com/albumentations-team/albumentations
pip install --upgrade opencv-contrib-python
pip install tqdm matplotlib numpy
```

> **Note:** For Google Colab, use the `!` prefix before each command.

---

## Configuration

All hyperparameters are centralized at the top of the notebook:

```python
TRAIN_IMG_FOLDER_PATH = "/content/Facial-Expression-Dataset/train"
VALID_IMG_FOLDER_PATH = "/content/Facial-Expression-Dataset/validation"

LR         = 0.001   # Learning rate
BATCH_SIZE = 32       # Batch size
EPOCHS     = 15       # Number of training epochs
MODEL_NAME = "efficientnet_b0"
```

---

## Usage

### Running the Notebook

Open the notebook in **Google Colab** or **Jupyter** and run cells top to bottom:

1. Install dependencies
2. Import libraries
3. Set configurations
4. Load and augment dataset
5. Create DataLoaders
6. Define the model
7. Train the model
8. Run inference

### Inference Example

```python
model.load_state_dict(torch.load("best.weights.pt"))
model.eval()

image, label = valid_set[0]
image = image.unsqueeze(0).to("cuda")

with torch.no_grad():
    logits = model(image)
    probs = torch.softmax(logits, dim=1)

view_classify(image.squeeze().cpu(), probs)
```

---

## Training Pipeline

### Data Augmentation

| Split      | Augmentations Applied                        |
|------------|----------------------------------------------|
| Train      | Random Horizontal Flip, Random Rotation ±20° |
| Validation | None (only ToTensor)                         |

### Training Loop

- Model saved automatically when **validation loss improves**
- Best weights stored as `best.weights.pt`

```
Epoch 1/15 [TRAIN] loss: 1.234567  acc: 0.521000
Epoch 1/15 [VALID] loss: 1.105432  acc: 0.601000
Saved Best Weights
...
```

### Metrics

- **Training Loss** — Cross-Entropy averaged over all batches
- **Validation Loss** — Cross-Entropy averaged over all batches
- **Accuracy** — Top-1 multiclass accuracy

---

## Results & Inference

The inference visualization displays:
- The input face image
- A **horizontal bar chart** with class probabilities for all 7 emotions

```python
view_classify(img, ps)
```

---

## References

- [EfficientNet Paper — Tan & Le (2019)](https://arxiv.org/abs/1905.11946)
- [timm library documentation](https://timm.fast.ai/)
- [PyTorch ImageFolder](https://pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html)
- [Dataset Source](https://github.com/parth1620/Facial-Expression-Dataset)
