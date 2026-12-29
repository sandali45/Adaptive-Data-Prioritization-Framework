# Adaptive Data Prioritization Framework

An attention-inspired training framework for CNNs that combines spatial attention, loss-based sample prioritization and phase-aware temporal adaptation.

Final-year research project, BSc (Hons) Computer Science, NSBM Green University, Sri Lanka (October 2026)

**Author:** Imalsha Sandali Nayanathara Madawala Gedara
**Supervisor:** Ms. Hirushi Dilpriya

## Overview

Standard mini-batch training treats image features, samples and training stages largely uniformly. This framework coordinates three mechanisms:

| Mechanism | What it does |
|---|---|
| **Spatial attention** | Emphasizes informative regions, such as handwriting strokes |
| **Loss-based sample prioritization** | Weights each sample by its own loss |
| **Phase-aware temporal adaptation** | Changes the weighting rule as training progresses |

The framework was evaluated on MNIST and EMNIST. A separate repository applies it to forensic handwritten text recognition.

## How it works

Per-sample losses are min-max normalized within each mini-batch to give a difficulty score `n`, which is turned into a priority weight (clamped to 0.3–1.0):

| Phase | Share of training | Priority | Effect |
|---|---|---|---|
| Early | 30% | `0.8 + 0.2(1 − n)` | Near-uniform, slightly favours easier samples |
| Middle | 40% | `0.5 + 0.5n` | More weight on harder samples |
| Late | 30% | `0.3 + 0.7n` | Strongest focus on persistent errors |

## Experimental setup

- Baseline: two 3×3 convolutional layers (32 and 64 channels), max pooling and a 128-unit dense layer
- 10 epochs, batch size 64, Adam, learning rate 0.001, seed 42
- Weight decay 0.0001 in the final adaptive framework

## Results

### MNIST ablation study

| Model | Test accuracy | Test loss |
|---|---|---|
| Baseline CNN | 98.97% | 0.0413 |
| + Spatial attention | 98.97% | 0.0324 |
| + Loss prioritization | 99.08% | 0.0338 |
| + Attention + prioritization (static) | 98.76% | 0.0396 |
| **Final adaptive framework** | **99.12%** | **0.0299** |

### Generalization on EMNIST

| Dataset | Baseline accuracy | Framework accuracy | Note |
|---|---|---|---|
| EMNIST Digits | 99.45% | 99.44% | Loss fell from 0.0308 to 0.0184 |
| EMNIST Letters | 93.33% | 93.24% | Loss was also lower |

### Robustness

The framework was more accurate than the baseline in all 11 corruption settings (Gaussian noise, salt-and-pepper noise, Gaussian blur). The largest gain was at salt-and-pepper level 0.20: **93.27% vs 91.91%**. At blur kernels 5 and 7, however, its loss was higher than the baseline's.

## Datasets

| Dataset | Use | Split (train / validation / test) |
|---|---|---|
| MNIST | Ablation and robustness | 50,000 / 10,000 / 10,000 |
| EMNIST Digits and Letters | Generalization | 80/20 train/validation, official test set |

Datasets are not included in this repository. Please follow each provider's terms of use.

## Getting started

> Update the file names below to match this repository.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
python train.py
```

A GPU is recommended for training. Inference with a trained checkpoint can run locally.

## Limitations

- Results come mainly from single runs, not repeated random seeds.
- Gains are dataset-dependent; the framework does not always give the highest accuracy.
- The temporal schedule was not found through exhaustive search.

## Publication

Presented as *"An Adaptive Data Prioritization Framework Inspired by Neural Attention Mechanism for Handwritten Image Classification"* at the NSBM Student Research Symposium on Innovative Technology (NSRSIT 2026), 8 July 2026.

