# EfficientNet-B0 Hyperparameter Optimization on Food-11

Systematic study of hyperparameters on image classification, following the NTU AI6103 deep-learning coursework specification:

- **Model:** EfficientNet-B0 (torchvision), SGD with momentum 0.9, batch size 128
- **Dataset:** Food-11 (16,643 images), resized to 100×100, per-channel mean/std whitening, random horizontal flip + random crop
- **Experiments:** initial learning rate (0.1 / 0.025 / 0.001) → cosine-annealing schedule → weight decay (5e-4 / 1e-4) → mixup (α = 0.2), trained up to 300 epochs
- **Report:** AAAI two-column format with training/validation loss and accuracy curves

## Results (from recorded run histories in `results/`)

| Run | Validation accuracy (final epoch) |
|---|---|
| Final optimized configuration (`final_optimized_history.json`) | 75.6% |
| 300-epoch cosine annealing + weight decay (`section4_final_history.json`) | 73.3% |

## Repository layout

```
src/      section2_preprocess.py, section3_train.py, section4_scheduler.py,
          Mixup.py, finalevaluation.py
figures/  learning-rate comparison, cosine/constant curves, mixup, AAAI-style plots
results/  training/validation loss & accuracy histories (JSON)
```

## Usage

```bash
# 1. Compute dataset mean/std and write preprocessed data
python src/section2_preprocess.py

# 2. Learning-rate search (15 epochs per LR)
python src/section3_train.py

# 3. Cosine-annealing schedule (300 epochs, best LR)
python src/section4_scheduler.py

# 4. Mixup augmentation (300 epochs, α = 0.2)
python src/Mixup.py

# 5. Hold-out test evaluation (checkpoints are not included; point --model_path at your checkpoint)
python src/finalevaluation.py --model_path results/model_final_epoch_300.pth --test_dir data/evaluation
```

## Notes

- Model checkpoints (`.pth`) and the Food-11 dataset are excluded from this repository (dataset available on Kaggle: `vermaavi/food11`).
- The experiment script comments are in Chinese; the produced figures and report are in English.
