"""Shared building blocks of Experiment 2: entity construction, daily windows, spectral
descriptors, classifier settings (GRID, FIXED) and model fitting. family_ablation.py
imports this module. Run directly, it reproduces an earlier spectral-only protocol
(feature sets B0-B4 below) that is not reported in the article.

Protocol:
  * Three time-ordered splits: train, validation, test.
  * The baseline does not depend on the spectral window (fixed 24 h and 7 d features).
  * The window length and the classifier setting are chosen on the validation split,
    separately and with the same budget for every feature set. The test split is only
    used once, after refitting on train + validation.
  * Paired bootstrap over entities (cards) for differences between feature sets.

Feature sets
  B0  baseline (no personal expectation, no Fourier)
  B1  B0 + deviation from the personal expected behavior (no Fourier)
  B2  B0 + spectral descriptors of the raw window
  B3  B0 + spectral descriptors of the residual (window minus expected behavior)
  B4  B1 + spectral descriptors of the residual

Usage:
  python -I spectral_protocol.py --dataset sparkov --data <dir> --outdir <dir>
  python -I spectral_protocol.py --dataset ieee    --data <dir> --outdir <dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

EPS = 1e-9
WINDOWS = (3, 7, 14)
GRID = [dict(max_leaf_nodes=15), dict(max_leaf_nodes=63)]
FIXED = dict(max_iter=200, learning_rate=0.05, early_stopping=False, random_state=0)


def day_of(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp() // 86400)


# ----------------------------------------------------------------------------- data
def load_sparkov(data_dir):
    # unix_time is offset by ~7 years from the datetime column; the datetime is used.
    cols = ["cc_num", "trans_date_trans_time", "amt", "is_fraud"]
    tr = pd.read_csv(Path(data_dir) / "fraudTrain.csv", usecols=cols)
    te = pd.read_csv(Path(data_dir) / "fraudTest.csv", usecols=cols)
    df = pd.concat([tr, te], ignore_index=True)
    ts = pd.to_datetime(df.pop("trans_date_trans_time"))
    df["t"] = ((ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype("int64")
    df = df.rename(columns={"cc_num": "entity", "amt": "amt", "is_fraud": "y"})
    cfg = dict(warmup=60, val_start=day_of("2020-01-01"), test_start=day_of("2020-06-22"))
    return df[["entity", "t", "amt", "y"]], cfg


def load_ieee(data_dir):
    # No account id exists: a proxy entity is built from card1, addr1 and the account
    # start day implied by D1 (days since the card's first transaction).
    cols = ["TransactionDT", "TransactionAmt", "isFraud", "card1", "addr1", "D1"]
    df = pd.read_csv(Path(data_dir) / "train_transaction.csv", usecols=cols)
    start = np.floor(df.TransactionDT / 86400.0 - df.D1)
    df["entity"] = (df.card1.astype(str) + "_" + df.addr1.astype(str) + "_" + start.astype(str))
    df = df.rename(columns={"TransactionDT": "t", "TransactionAmt": "amt", "isFraud": "y"})
    df["t"] = df["t"].astype("int64")
    # time is relative: day numbers start near 1; fixed fractions of the ~182-day span
    cfg = dict(warmup=30, val_start=105, test_start=140)
    return df[["entity", "t", "amt", "y"]], cfg


# ------------------------------------------------------------------------- features
def spectral(R, prefix, days):
    """Windowed rFFT descriptors of rows of R (n, 24*days); DC excluded."""
    W = 24 * days
    K = W // 2
    F = np.fft.rfft(R * np.hanning(W), axis=1)
    P = (F.real ** 2 + F.imag ** 2)[:, 1:] + EPS
    p = P / P.sum(1, keepdims=True)
    k = np.arange(1, K + 1)

    def band(lo, hi):
        return p[:, lo - 1:hi].sum(1)

    return {
        f"{prefix}_entropy": -(p * np.log(p)).sum(1) / np.log(K),
        f"{prefix}_flatness": np.exp(np.log(P).mean(1)) / P.mean(1),
        f"{prefix}_peak": P.max(1) / P.mean(1),
        f"{prefix}_centroid": (p * k).sum(1) / K,
        f"{prefix}_b_low": band(1, days - 2),
        f"{prefix}_b_day": band(days - 1, days + 1),
        f"{prefix}_b_harm": band(days + 2, 4 * days),
        f"{prefix}_b_high": band(4 * days + 1, K),
    }


def entity_features(g, cfg):
    t = g["t"].to_numpy()
    a = g["amt"].to_numpy(float)
    f = g["y"].to_numpy()
    hidx = t // 3600
    h0 = (hidx.min() // 24) * 24
    H = int(((hidx.max() - h0) // 24 + 1) * 24)
    D = H // 24
    warm = cfg["warmup"]
    if D <= warm:
        return None
    i = (hidx - h0).astype(int)
    C = np.bincount(i, minlength=H).astype(float)
    A = np.bincount(i, weights=a, minlength=H)
    M = np.zeros(H)
    np.maximum.at(M, i, a)
    Fr = np.bincount(i, weights=f, minlength=H)

    wu = C[: 24 * warm].reshape(warm, 24)           # expected behavior from warmup
    prof = wu.sum(0) + 0.5
    prof = prof / prof.sum()
    daily = wu.sum(1)
    mu, sd = daily.mean(), daily.std()

    d = np.arange(warm, D)
    dabs = h0 // 24 + d
    split = np.where(dabs < cfg["val_start"], 0,
             np.where(dabs < cfg["test_start"] - 1, 1,
              np.where(dabs >= cfg["test_start"], 2, -1)))
    keep = split >= 0
    d, split = d[keep], split[keep]
    if len(d) == 0:
        return None

    day = lambda arr: sliding_window_view(arr, 24)[24 * d]
    win = lambda arr, n: sliding_window_view(arr, 24 * n)[24 * (d - (n - 1))]
    C24, A24, M24, F24 = day(C), day(A), day(M), day(Fr)
    n24 = C24.sum(1)
    out = {
        "split": split,
        "y": (F24.sum(1) > 0).astype(int),
        "n24": n24,
        "amt_sum24": A24.sum(1),
        "amt_max24": M24.max(1),
        "amt_mean24": A24.sum(1) / np.maximum(n24, 1),
        "max_hour24": C24.max(1),
        "n7": win(C, 7).sum(1),
        "amt_sum7": win(A, 7).sum(1),
    }
    blocks = C24.reshape(len(d), 4, 6).sum(2)
    for b in range(4):
        out[f"block{b}"] = blocks[:, b]
    e24 = mu * prof
    out["dev_l1"] = np.abs(C24 - e24).sum(1)
    out["dev_z"] = (n24 - mu) / (sd + 1.0)
    out["dev_nll"] = -(C24 * np.log(prof)).sum(1) / np.maximum(n24, 1)
    for n in WINDOWS:
        X = win(C, n)
        out.update(spectral(X - X.mean(1, keepdims=True), f"raw{n}", n))
        out.update(spectral(X - np.tile(mu * prof, n), f"res{n}", n))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- model
def recall_at_fpr(y, s, target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= target].max())


def fit_score(cols, params, train, evalset):
    clf = HistGradientBoostingClassifier(**FIXED, **params)
    clf.fit(train[cols], train.y)
    return clf.predict_proba(evalset[cols])[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sparkov", "ieee"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--boot", type=int, default=300)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.dataset

    df, cfg = (load_sparkov if tag == "sparkov" else load_ieee)(args.data)
    n_ent_all = df.entity.nunique()
    n_fraud_all = int(df.y.sum())
    span = df.groupby("entity").t.agg(["min", "max"])
    ok = span.index[(span["max"] - span["min"]) / 86400 > cfg["warmup"]]
    df = df[df.entity.isin(ok)].sort_values(["entity", "t"], kind="stable")
    print(f"[{tag}] entities: {n_ent_all} total, {len(ok)} with history > warmup "
          f"({cfg['warmup']} d); fraud transactions covered: "
          f"{int(df.y.sum())}/{n_fraud_all}")

    parts = []
    for ent, g in df.groupby("entity", sort=False):
        r = entity_features(g, cfg)
        if r is not None:
            r.insert(0, "entity", ent)
            parts.append(r)
    data = pd.concat(parts, ignore_index=True)
    tr, va, te = (data[data.split == s].reset_index(drop=True) for s in (0, 1, 2))
    for name, s in (("train", tr), ("val", va), ("test", te)):
        print(f"  {name}: {len(s)} windows, {int(s.y.sum())} positives ({s.y.mean():.4f}), "
              f"{s.entity.nunique()} entities")

    base = ["n24", "amt_sum24", "amt_max24", "amt_mean24", "max_hour24",
            "n7", "amt_sum7", "block0", "block1", "block2", "block3"]
    dev = ["dev_l1", "dev_z", "dev_nll"]
    spec = lambda kind, n: [c for c in data.columns if c.startswith(f"{kind}{n}_")]
    families = {
        "B0": lambda n: base,
        "B1": lambda n: base + dev,
        "B2": lambda n: base + spec("raw", n),
        "B3": lambda n: base + spec("res", n),
        "B4": lambda n: base + dev + spec("res", n),
    }
    uses_window = {"B0": False, "B1": False, "B2": True, "B3": True, "B4": True}

    # model selection on the validation split
    sel_rows, chosen = [], {}
    for fam, colf in families.items():
        best = None
        for n in (WINDOWS if uses_window[fam] else (None,)):
            cols = colf(n)
            for gi, params in enumerate(GRID):
                s = fit_score(cols, params, tr, va)
                ap_ = average_precision_score(va.y, s)
                sel_rows.append({"family": fam, "window_days": n, "grid": gi,
                                 "val_AUPRC": ap_})
                if best is None or ap_ > best[0]:
                    best = (ap_, n, gi)
        chosen[fam] = best
        print(f"  {fam}: val AUPRC {best[0]:.4f} (window {best[1]}, grid {best[2]})")
    pd.DataFrame(sel_rows).to_csv(outdir / f"{tag}_validation.csv", index=False)

    # refit on train + validation, evaluate once on test
    trva = pd.concat([tr, va], ignore_index=True)
    scores = {}
    for fam, (_, n, gi) in chosen.items():
        scores[fam] = fit_score(families[fam](n), GRID[gi], trva, te)
    best_nonfft = "B0" if chosen["B0"][0] >= chosen["B1"][0] else "B1"
    print(f"  best non-FFT baseline on validation: {best_nonfft}")

    y = te.y.to_numpy()
    groups = te.groupby("entity").indices
    ents = list(groups.keys())
    rng = np.random.default_rng(0)
    boot = {f: [] for f in families}
    for _ in range(args.boot):
        idx = np.concatenate([groups[ents[j]] for j in rng.integers(0, len(ents), len(ents))])
        if y[idx].sum() == 0:
            continue
        for f in families:
            boot[f].append(average_precision_score(y[idx], scores[f][idx]))
    boot = {f: np.array(v) for f, v in boot.items()}

    rows = []
    for f in families:
        lo, hi = np.percentile(boot[f], [2.5, 97.5])
        rows.append({"dataset": tag, "family": f, "window_days": chosen[f][1],
                     "grid": chosen[f][2], "val_AUPRC": chosen[f][0],
                     "test_AUPRC": average_precision_score(y, scores[f]),
                     "ci_lo": lo, "ci_hi": hi,
                     "test_AUROC": roc_auc_score(y, scores[f]),
                     "recall@1%FPR": recall_at_fpr(y, scores[f])})
    res = pd.DataFrame(rows)
    res.to_csv(outdir / f"{tag}_test.csv", index=False)

    comps = [("B2", "B0"), ("B3", "B0"), ("B4", "B1"), ("B3", best_nonfft)]
    crow = []
    for a_, b_ in comps:
        diff = boot[a_] - boot[b_]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        crow.append({"dataset": tag, "comparison": f"{a_} - {b_}",
                     "dAUPRC": average_precision_score(y, scores[a_])
                               - average_precision_score(y, scores[b_]),
                     "ci_lo": lo, "ci_hi": hi})
    comp = pd.DataFrame(crow)
    comp.to_csv(outdir / f"{tag}_comparisons.csv", index=False)
    fmt = lambda v: f"{v:.4f}"
    print("\n" + res.to_string(index=False, float_format=fmt))
    print("\n" + comp.to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
