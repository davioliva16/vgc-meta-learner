# VGC Team Completion Model — V1

Given 4 known Pokemon on a VGC team, predict the 2 missing species. Optionally apply a **sauce meter** at inference time to bias predictions toward lower-usage picks.

---

## Dataset

| Stat | Value |
|---|---|
| Tournaments | 24 |
| Team entries | 1,375 |
| Total Pokemon | 8,250 |
| Missing per prediction | 2 (fixed for V1) |

---

## File layout

```
project/
├── data/
│   └── {regulation}/
│       ├── raw.json                        # scraped tournament data
│       └── processed/
│           ├── vocab.json                  # slug → one-hot index
│           ├── usage.json                  # slug → usage rate (0–1)
│           └── success_rate.json           # slug → normalized success score
├── src/
│   ├── preprocess.py                       # raw JSON → processed outputs
│   ├── train.py                            # model definition + training loop
│   └── infer.py                            # inference + sauce meter logic
└── models/
    └── {regulation}/
        └── v1.pt                           # saved weights
```

---

## Model architecture

Input: 4 known Pokemon, each one-hot encoded and concatenated (`4 × vocab_size`).

```
Input:    4 × vocab_size  (e.g. 4 × 150 = 600 dims)
Hidden 1: 512 units, ReLU
Hidden 2: 256 units, ReLU
Output:   2 × vocab_size  (two independent softmax heads)
```

Each head predicts one of the two missing slots. Loss is the sum of cross-entropy on both heads. Both orderings of the target pair are included in training for order invariance.

### Post-processing

After inference:
1. Remove species already in the 4 known slots
2. Remove species banned in the current regulation
3. If both heads predict the same species, re-sample head 2 from the next highest logit

---

## Sauce meter

An inference-only feature that biases predictions toward lower-usage picks. No retraining required.

```python
adjusted_logits = raw_logits - (usage_rate * max_penalty * sauce_level)
```

| `sauce_level` | Effect |
|---|---|
| 0.0 | Pure model output, meta picks |
| 0.5 | Mild nudge toward less common picks |
| 1.0 | Noticeable creativity, uncommon picks surface |
| 2.0+ | World Champ Difference — rare picks strongly preferred |

Species appearing in fewer than 5 teams receive zero penalty.
