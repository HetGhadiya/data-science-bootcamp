# Week 5 - CNNs on CIFAR-10: from scratch vs transfer learning

A CIFAR-10 classifier built two ways in PyTorch: a CNN trained from scratch, and a pretrained ResNet-18 (frozen head, then fine-tuned). Includes augmentation (`transforms.v2`), LR comparison, mixed precision, error analysis and Grad-CAM.

## Contents
| Path | Description |
|---|---|
| `week5_cnn_cifar10.ipynb` | Everything: theory, hand conv example, data, both models, error analysis, Grad-CAM, report |
| `weights/` | Saved weights: `scratch_cnn.pt`, `resnet18_finetuned.pt` (created by the notebook) |
| `outputs/` | Plots + `accuracy_report.md` + `results.json` (created by the notebook) |

## Results
_Paste the table from `outputs/accuracy_report.md`:_

| Model | Test acc | Train time | Params (M) | Size (MB) |
|---|---|---|---|---|
| Scratch CNN | _fill_ | _fill_ | _fill_ | _fill_ |
| ResNet-18 (head only) | _fill_ | _fill_ | _fill_ | _fill_ |
| ResNet-18 (fine-tuned) | _fill_ | _fill_ | _fill_ | _fill_ |

## Plots
![confusion scratch](outputs/confusion_scratch.png)
![confusion resnet18](outputs/confusion_resnet18.png)
![misclassified](outputs/misclassified_scratch.png)

## Trade-offs
1. _fill in_
2. _fill in_
3. _fill in_

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook week5_cnn_cifar10.ipynb
```
A GPU is strongly recommended (Colab/Kaggle work). Set `QUICK_TEST = True` in the first cell for a few-minute smoke test on a data subset.
