# VGC Team Completion Model — V1

Given 4 known Pokemon on a VGC team, predict the 2 missing species. The model reads top-placement tournament results for a given regulation and trains a multi-head MLP to predict likely teammates. An optional **sauce meter** biases predictions toward lower-usage picks at inference time.

---

## Dataset (Regulation F)

| Stat | Value |
|---|---|
| Tournaments | 24 |
| Team entries | 1,375 |
| Unique species (vocab) | 130 |
| Training pairs | 41,250 (30 augmented samples per team) |
| Train / Val / Test split | 80% / 10% / 10% |

### Data augmentation

Each team of 6 produces 30 training samples:

- All C(6,4) = **15 combinations** of 4 known Pokemon are enumerated
- The remaining 2 are the targets
- **Both orderings** of the target pair are added as separate samples (order invariance)
- The 4 known Pokemon are shuffled randomly per split

---

## Model architecture

Each of the 4 known Pokemon is one-hot encoded and concatenated into a flat input vector.

```
Input:    4 × 130 = 520 dims
Hidden 1: 512 units, ReLU, Dropout(0.3)
Hidden 2: 256 units, ReLU, Dropout(0.3)
Head 1:   130-dim softmax  →  slot 5
Head 2:   130-dim softmax  →  slot 6
```

Loss is the sum of cross-entropy on both heads:

```
loss = CE(head1, target1) + CE(head2, target2)
```

**Training:** Adam (lr=1e-3), batch size 256, 50 epochs.

### Post-processing

After inference:
1. Mask out species already in the 4 known slots
2. Mask out any regulation ban-list species
3. If both heads predict the same species, re-sample head 2 from the next highest logit

---

## Results (Regulation F, test set — 4,125 samples)

|  | exact-pair | any-correct |
|---|---|---|
| Usage baseline (always pick top-2 meta) | 5.0% | 42.3% |
| **Model (V1)** | **26.9%** | **90.4%** |

- **exact-pair**: both predicted species match the target pair (as a set)
- **any-correct**: at least one predicted species matches a target

The model gets at least one slot right ~9 out of 10 times and is ~5× better than the naive usage baseline on exact-pair accuracy. Train and validation loss track closely throughout training — no significant overfitting.

![Training vs Validation Loss](models/sv_reg_F/loss.png)

---

## Sauce meter

An inference-only feature — no retraining needed. Applies a usage penalty to each species' raw logits before taking the top pick:

```python
adjusted_logits = raw_logits - (usage_rate * max_penalty * sauce_level)
```

Species appearing in fewer than 5 teams are exempt from the penalty (the model has too few signal on them to make meaningful predictions).

| `sauce_level` | Effect |
|---|---|
| 0.0 | Pure model output, meta picks |
| 1.0 | Mild nudge toward less common picks |
| 2.0 | Noticeable creativity, uncommon picks surface |
| 5.0 | World Champ Difference: rare picks strongly preferred |
| 50.0 | Maybe you can win with your favorites... 
---

## Usage

```bash
# Preprocess raw tournament data
python src/preprocess.py --regulation sv_reg_F

# Train
python src/train.py --regulation sv_reg_F

# Infer (sauce optional)
python src/infer.py --known tornadus urshifu amoonguss flutter-mane
python src/infer.py --known tornadus urshifu amoonguss flutter-mane --sauce 1.5
```

All scripts default to `sv_reg_F` if `--regulation` is omitted.

---

PS: This is a silly personal project that abuses my obsession with Pokemon to improve my skills in machine learning. In no way, shape, or form is it meant to provide meaningful VGC insights.
