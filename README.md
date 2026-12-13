# Signal-Aware Fraud Detection

Code and results for the article *Signal-Aware Fraud Detection: Observability Across the Adversarial Lifecycle and the Cost of Exploiting Each Signal Family* (S. S. Ribeiro, F. L. L. de Mendonça, L. P. de Melo; submitted to the Journal of the Brazilian Computer Society).

The article organizes fraud-relevant evidence into four signal families (temporal, distributional, structural and contextual) and examines it in two experiments.

| Folder | Experiment | Question |
|---|---|---|
| [`experiment1/`](experiment1) | Synthetic environment of 100 accounts over 30 days with three injected adversarial scenarios | Which family makes each scenario observable, and at which lifecycle stage? |
| [`experiment2/`](experiment2) | Per-family ablation on the public IEEE-CIS and Sparkov datasets | What does each family add to detection, and at what extraction cost? |

`experiment1/` is a Git submodule that points to the original repository of Experiment 1, [SaraSantedicola/signal-aware-fraud-experiment](https://github.com/SaraSantedicola/signal-aware-fraud-experiment). Clone with submodules to get both experiments:

```
git clone --recurse-submodules https://github.com/peotta/signal-aware-fraud-detection.git
```

The public datasets of Experiment 2 are not redistributed here; [`experiment2/README.md`](experiment2/README.md) explains how to obtain them.

## Requirements

Python 3.14 with NumPy 2.5, pandas 3.1 and scikit-learn 1.9 (see [`requirements.txt`](requirements.txt)). Experiment 1 lists its own requirements in its repository.

## License

The contents of this repository are released under the [MIT License](LICENSE). The `experiment1/` submodule is governed by the terms of its own repository.
