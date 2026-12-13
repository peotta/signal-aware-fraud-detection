# Experiment 2: detection gain and extraction cost per signal family

Per-family ablation on two public card-transaction datasets. The unit is one day of activity of an entity; the data are split by time into training, validation and test periods; the tree size of a gradient-boosted classifier (and, for spectral features, the window length) is chosen on validation; the test period is evaluated once; uncertainty comes from a paired bootstrap over entities; and the extraction of each family is timed separately.

## Signal families

| Code | Family | Features |
|---|---|---|
| D | Distributional | Sum, maximum and mean amount in 24 h; sum in 7 days |
| T | Temporal aggregates | Transactions in 24 h and 7 days; busiest hour; transactions per 6-hour block |
| R | Account-relative deviation | Deviation of the day's hourly counts from the entity's expected profile |
| S | Spectral | FFT descriptors of the raw and residual hourly counts over 3, 7 or 14 days |
| C | Contextual | Novelty of product, e-mail domain, device, OS and browser (IEEE-CIS); merchant, category and distance (Sparkov) |
| G | Structural | Number of other entities sharing the card, card and e-mail domain, or device (IEEE-CIS), or the merchant (Sparkov), in earlier days |

Feature sets: each family alone, D+T, all families (ALL) and ALL minus each family.

## Data

Download the datasets from Kaggle and place the CSV files in two folders:

| Dataset | Source | Files used |
|---|---|---|
| IEEE-CIS | [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/c/ieee-fraud-detection) | `train_transaction.csv`, `train_identity.csv` |
| Sparkov | [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) | `fraudTrain.csv`, `fraudTest.csv` |

## Running

```
python -I family_ablation.py --dataset ieee    --data <ieee-cis folder> --outdir results/main
python -I family_ablation.py --dataset sparkov --data <sparkov folder>  --outdir results/main
python -I timing_repeat.py   --dataset ieee    --data <ieee-cis folder> --out results/main/ieee_timing_median.csv
python -I timing_repeat.py   --dataset sparkov --data <sparkov folder>  --out results/main/sparkov_timing_median.csv

# robustness to label propagation: keep only windows up to each entity's first positive window
python -I family_ablation.py --dataset ieee --data <ieee-cis folder> --outdir results/first_fraud --first-only
# same, with the tree size fixed (0: 15 leaves, 1: 63 leaves) instead of chosen on validation
python -I family_ablation.py --dataset ieee --data <ieee-cis folder> --outdir results/first_fraud_grid0 --first-only --grid 0
```

`spectral_protocol.py` holds the shared entity construction, spectral descriptors and classifier settings. The IEEE-CIS run needs about 16 GB of memory; features are stored in single precision for that reason, while the Sparkov results were produced in double precision.

## Results and article tables

| File | Content | Article |
|---|---|---|
| `results/main/*_test.csv` | Test AUPRC with 95% bootstrap interval, AUROC and recall at 1% FPR for every feature set | Table 6 |
| `results/main/*_comparisons.csv` | Paired differences ALL vs. ALL minus each family, and ALL vs. D+T | Table 7 |
| `results/main/*_timing_median.csv` | Median extraction time per family over three runs | Table 8, Figure 5 |
| `results/main/*_validation.csv` | Validation AUPRC of every configuration tried | Model selection |
| `results/first_fraud/` | Same analysis keeping only each entity's first positive window (IEEE-CIS) | Table 7 |
| `results/first_fraud_grid0/`, `results/first_fraud_grid1/` | First-fraud analysis with the tree size fixed at 15 and 63 leaves | Section 6.3 |
| `results/logs/` | Console output of the runs | |

Measurements were taken on an Intel Core i5-9500T with 16 GB of memory.
