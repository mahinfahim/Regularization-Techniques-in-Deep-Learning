# Task 21 – Regularization Techniques in Deep Learning

**PKCERT AI & Software Development Internship**

## Objective

Develop practical skills in improving deep learning model performance using regularization
techniques including Dropout, Batch Normalization, and Early Stopping.

## Dataset

**Connectionist Bench (Sonar, Mines vs. Rocks)** — 208 samples, 60 continuous sonar-return
features, binary target (`Rock` / `Mine`). Chosen because its small size relative to a deep
network's parameter count makes overfitting easy to trigger and easy to see — which is the
whole point of this task.

- Split: 60% train (124) / 20% validation (42) / 20% test (42), stratified.
- Preprocessing: `StandardScaler` fit only on the training split (no leakage).

## Models Compared

All four models share the same base architecture (`60 → 128 → 64 → 32 → 1`, ReLU, Adam,
`BCEWithLogitsLoss`, batch size 16) so the only thing that changes is the regularization
applied:

1. **Baseline** — no regularization, fixed 200 epochs.
2. **Dropout** — `p=0.4` after each hidden layer, fixed 200 epochs.
3. **Batch Normalization** — `BatchNorm1d` after each hidden linear layer, fixed 200 epochs.
4. **Early Stopping** — baseline architecture, training halted after 15 epochs without
   validation-loss improvement, best weights restored.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1-Score | Train/Val Loss Gap | Epochs Trained |
|---|---|---|---|---|---|---|
| Baseline (no regularization) | 0.857 | — | — | 0.833 | 1.218 | 200 |
| Dropout (p=0.4) | 0.833 | 0.833 | 0.789 | 0.811 | 2.551* | 200 |
| Batch Normalization | 0.810 | 0.923 | 0.632 | 0.750 | 1.453 | 200 |
| **Early Stopping** | **0.881** | 0.938 | 0.789 | **0.857** | **0.737** | **23** |

\* Dropout's loss-gap number isn't directly comparable to the others — see the notebook's
Part D discussion for why (training-mode loss with Dropout active is inflated relative to
noise-free evaluation loss).

**Headline finding:** Early Stopping was the clear winner on this dataset — best accuracy,
best F1, smallest overfitting gap, and it got there in 23 epochs instead of 200. Dropout and
Batch Normalization did not beat the plain baseline on raw test metrics in this run, which is
itself a useful, honestly-reported result: regularization isn't automatically an improvement —
its payoff depends on dataset size, batch size, and how well-tuned the technique's own
hyperparameters are for the data at hand. Full advantages/limitations discussion and a
recommendation (Early Stopping + a lighter Dropout rate as the best next step) are in Part D
of the notebook.

## Files

- `Task21_Regularization_Techniques.ipynb` — full executed notebook (Parts A–D, all outputs
  and plots inline)
- `sonar.csv` — dataset used
- `*.png` — exported figures (EDA, loss curves, confusion matrices, comparison plots)

## How to Run

```bash
pip install torch scikit-learn pandas numpy matplotlib seaborn
jupyter notebook Task21_Regularization_Techniques.ipynb
```
