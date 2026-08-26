# 🌱 EfficientNet-B0 Hyperparameter Optimization on Food-11

![Python](https://img.shields.io/badge/Python-3.10-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange) ![EfficientNet](https://img.shields.io/badge/Model-EfficientNet--B0-2E74B5) ![Food-11](https://img.shields.io/badge/Dataset-Food--11-228B22) ![License](https://img.shields.io/badge/License-MIT-green)

**A systematic 300-epoch study of initial learning rate, cosine-annealing schedule, weight decay, and mixup augmentation** for EfficientNet-B0 image classification on Food-11 — following the NTU AI6103 deep-learning coursework specification and reported in AAAI two-column format.

---

## ✨ Highlights

- **Model & optimizer** — EfficientNet-B0 (torchvision), SGD with momentum 0.9, batch size 128, input 100×100 with per-channel mean/std whitening.
- **Data** — Food-11 (16,643 images: 9,866 train / 3,430 val / 3,347 test) with random horizontal flip + random crop augmentation.
- **Experiments** — learning-rate search → cosine annealing → weight decay (5e-4 / 1e-4) → mixup (α = 0.2), each configuration trained up to **300 epochs**.
- **Reporting** — training/validation loss & accuracy curves; final hold-out test evaluation on the best configuration.

## 🧪 Experiment design

| Section | Question | Setup |
|---|---|---|
| 3 · Learning rate | Which initial LR is best? | 0.1 / 0.025 / 0.001, 15 epochs |
| 4 · LR schedule | Does cosine annealing help? | 300 epochs, best LR |
| 5 · Weight decay | Regularization effect | λ = 5e-4 / 1e-4, 300 epochs |
| 6 · Mixup | Effect of data augmentation | α = 0.2, 300 epochs |
| 7 · Test | Hold-out generalization | Best configuration, Food-11 test set |

## 📊 Results (recorded run histories)

| Run | Validation accuracy (final epoch) | History file |
|---|---|---|
| Final optimized configuration | **75.6%** | `results/final_optimized_history.json` |
| 300-epoch cosine annealing + weight decay | 73.3% | `results/section4_final_history.json` |

> The best learning rate was **0.025** (minimizes training loss while staying stable on validation).

## 📁 Repository structure

```
.
├── src/        # section2_preprocess.py · section3_train.py · section4_scheduler.py
│               # Mixup.py · finalevaluation.py
├── figures/    # LR comparison, cosine/constant curves, mixup, AAAI-style plots
├── results/    # training/validation loss & accuracy histories (JSON)
└── requirements.txt
```

## 🚀 Quick start

```bash
# 1 · Compute dataset mean/std and prepare preprocessed data
python src/section2_preprocess.py

# 2 · Learning-rate search (15 epochs per LR)
python src/section3_train.py

# 3 · Cosine-annealing schedule (300 epochs, best LR)
python src/section4_scheduler.py

# 4 · Mixup augmentation (300 epochs, α = 0.2)
python src/Mixup.py

# 5 · Hold-out test evaluation
python src/finalevaluation.py \
  --model_path results/model_final_epoch_300.pth \
  --test_dir data/evaluation
```

## 📝 Notes

- Model checkpoints (`.pth`) and the Food-11 dataset are **not included** in this repository — the dataset is available on [Kaggle: vermaavi/food11](https://www.kaggle.com/datasets/vermaavi/food11).
- Experiment script comments are in Chinese; figures and the report are in English.
