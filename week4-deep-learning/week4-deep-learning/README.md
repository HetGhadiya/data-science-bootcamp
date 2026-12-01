# Week 4 - Deep Learning Foundations (PyTorch + Keras 3)

MNIST MLP built three ways: a pure-Python autograd engine, a hand-written PyTorch training loop, and Keras 3 (TensorFlow backend).

## Contents
| File | Description |
|---|---|
| `week4_all_in_one.ipynb` | Theory, micrograd, PyTorch MLP, Keras 3 MLP, regularisation experiment, comparison |
| `micrograd.py` | Scalar autograd engine + MLP (inspired by Karpathy's micrograd). `python micrograd.py` runs a gradient check and a toy training run |
| `outputs/` | Saved plots: loss/accuracy curves, regularisation, LR scheduler, PyTorch vs Keras |

## Results
| Model | Test accuracy |
|---|---|
| PyTorch MLP (784-256-128-10, dropout 0.2, AdamW) | _fill in_ % |
| Keras 3 MLP (same architecture) | _fill in_ % |

## Regularisation experiment
Oversized MLP (1024-1024) on 5,000 images, 40 epochs: none vs dropout vs weight decay vs batch-norm vs all.
_Add one-line conclusion and embed `outputs/pt_regularisation.png`._

## Framework differences
1. _fill in_
2. _fill in_
3. _fill in_

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook week4_all_in_one.ipynb   # run all cells top to bottom
```
