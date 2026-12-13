"""Per-family ablation of signal families on IEEE-CIS and Sparkov.

Same entities, daily windows, time-ordered splits, model selection and paired bootstrap
as spectral_protocol.py. The window features of spectral_protocol.entity_features are
recomputed here family by family so that the extraction cost of each family can be
timed separately; their values are identical.

Families (one daily window per entity):
  D  distributional   amount sum, max and mean in 24 h; amount sum in 7 d
  T  temporal         counts in 24 h and 7 d, busiest hour, counts per 6-h block
  R  account-relative deviation of the day's hourly counts from the entity's expected
                      profile (warm-up period): L1, z-score, mean surprise
  S  spectral         FFT descriptors of the raw and residual hourly counts over the
                      window chosen on validation (3, 7 or 14 d)
  C  contextual       values new to the entity and access/location context
                      sparkov: new merchant, new category, customer-merchant distance
                      ieee:    new product, new purchaser/recipient e-mail domain,
                               purchaser/recipient mismatch, dist1, and from the
                               identity table new device, OS and browser, mobile use
  G  structural       how many other entities share the same counterpart in the
                      previous days (computed from earlier days only, no labels)
                      sparkov: other cards that used the merchant in the previous 7 d
                      ieee:    other entities with the same card1, card1 + e-mail
                               domain, or device fingerprint (model, OS, browser,
                               resolution) in the previous 30 d

Feature sets: each family alone, DT (amount and count aggregates), ALL, and ALL minus each family.
Novelty is causal (a value is new if the entity never used it before the transaction).

Usage:
  python -I family_ablation.py --dataset ieee --data <dir> --outdir <dir> [--boot 1000]
                               [--first-only] [--grid 0|1]
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spectral_protocol as sp  # noqa: E402

T = defaultdict(float)
FAMS = ["D", "T", "R", "S", "C", "G"]


class tick:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *a):
        T[self.name] += time.perf_counter() - self.t0


# ----------------------------------------------------------------------------- data
def load(tag, data_dir):
    data_dir = Path(data_dir)
    if tag == "sparkov":
        cols = ["cc_num", "trans_date_trans_time", "amt", "is_fraud", "merchant",
                "category", "lat", "long", "merch_lat", "merch_long"]
        df = pd.concat([pd.read_csv(data_dir / f, usecols=cols)
                        for f in ("fraudTrain.csv", "fraudTest.csv")], ignore_index=True)
        ts = pd.to_datetime(df.pop("trans_date_trans_time"))
        df["t"] = ((ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype("int64")
        df = df.rename(columns={"cc_num": "entity", "is_fraud": "y"})
        cfg = dict(warmup=60, val_start=sp.day_of("2020-01-01"),
                   test_start=sp.day_of("2020-06-22"))
    else:
        cols = ["TransactionDT", "TransactionAmt", "isFraud", "card1", "addr1", "D1",
                "ProductCD", "P_emaildomain", "R_emaildomain", "dist1"]
        df = pd.read_csv(data_dir / "train_transaction.csv", usecols=cols + ["TransactionID"])
        idn = pd.read_csv(data_dir / "train_identity.csv",
                          usecols=["TransactionID", "DeviceType", "DeviceInfo",
                                   "id_30", "id_31", "id_33"])
        df = df.merge(idn, on="TransactionID", how="left").drop(columns="TransactionID")
        start = np.floor(df.TransactionDT / 86400.0 - df.D1)
        df["entity"] = (df.card1.astype(str) + "_" + df.addr1.astype(str) + "_"
                        + start.astype(str))
        df = df.rename(columns={"TransactionDT": "t", "TransactionAmt": "amt",
                                "isFraud": "y"})
        df["t"] = df["t"].astype("int64")
        cfg = dict(warmup=30, val_start=105, test_start=140)
    return df, cfg


def is_new(df, col):
    """1 if the entity never used this (non-missing) value before; causal."""
    v = df[col]
    first = df.groupby(["entity", col], sort=False).cumcount().eq(0)
    return (first & v.notna()).astype(float).to_numpy()


def past_degree(key, ent, day, W):
    """Other entities seen with the same key in days [day - W, day - 1]."""
    p = pd.DataFrame({"k": key, "e": ent, "d": day}).drop_duplicates()
    p = p[p.k >= 0]
    cov = pd.concat([p.assign(d=p.d + s) for s in range(1, W + 1)], ignore_index=True)
    cov = cov.drop_duplicates()
    deg = cov.groupby(["k", "d"]).size().rename("deg").reset_index()
    cov["self"] = 1
    q = pd.DataFrame({"k": key, "e": ent, "d": day})
    q = q.merge(deg, on=["k", "d"], how="left").merge(cov, on=["k", "e", "d"], how="left")
    out = q.deg.fillna(0).to_numpy() - q.self.fillna(0).to_numpy()
    out[np.asarray(key) < 0] = np.nan
    return out


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def transaction_context(tag, df):
    """Per-transaction contextual (C) and structural (G) inputs, timed per family."""
    day = (df.t.to_numpy() // 86400).astype(np.int64)
    ent = pd.factorize(df.entity)[0]
    with tick("C_prep"):
        if tag == "sparkov":
            ctx = {"new_merch": is_new(df, "merchant"),
                   "new_cat": is_new(df, "category"),
                   "dist": haversine(df.lat.to_numpy(), df.long.to_numpy(),
                                     df.merch_lat.to_numpy(), df.merch_long.to_numpy())}
        else:
            pe, re_ = df.P_emaildomain, df.R_emaildomain
            ctx = {"new_prod": is_new(df, "ProductCD"),
                   "new_pemail": is_new(df, "P_emaildomain"),
                   "new_remail": is_new(df, "R_emaildomain"),
                   "mismatch": (pe.notna() & re_.notna() & (pe != re_)).astype(float).to_numpy(),
                   "dist": df.dist1.to_numpy(float),
                   "new_device": is_new(df, "DeviceInfo"),
                   "new_os": is_new(df, "id_30"),
                   "new_browser": is_new(df, "id_31"),
                   "mobile": (df.DeviceType == "mobile").astype(float).to_numpy()}
    with tick("G_prep"):
        if tag == "sparkov":
            k = pd.factorize(df.merchant)[0]
            stru = {"deg_a": past_degree(k, ent, day, 7)}
        else:
            k1 = pd.factorize(df.card1)[0]
            k2 = pd.factorize(df.card1.astype(str) + "|" + df.P_emaildomain.astype(str))[0]
            k2 = np.where(df.P_emaildomain.isna().to_numpy(), -1, k2)
            # device fingerprint: model, OS, browser and screen resolution
            fp = (df.DeviceInfo.astype(str) + "|" + df.id_30.astype(str) + "|"
                  + df.id_31.astype(str) + "|" + df.id_33.astype(str))
            k3 = np.where(df.DeviceInfo.isna().to_numpy(), -1, pd.factorize(fp)[0])
            stru = {"deg_a": past_degree(k1, ent, day, 30),
                    "deg_b": past_degree(k2, ent, day, 30),
                    "deg_c": past_degree(k3, ent, day, 30)}
    return ctx, stru


# ------------------------------------------------------------------------- features
def entity_rows(g, cfg, ctx, stru, tag):
    with tick("shared_binning"):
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
        d = np.arange(warm, D)
        dabs = h0 // 24 + d
        split = np.where(dabs < cfg["val_start"], 0,
                 np.where(dabs < cfg["test_start"] - 1, 1,
                  np.where(dabs >= cfg["test_start"], 2, -1)))
        keep = split >= 0
        d, split = d[keep], split[keep]
        if len(d) == 0:
            return None
        C = np.bincount(i, minlength=H).astype(float)
        Fr = np.bincount(i, weights=f, minlength=H)
        day = lambda arr: sliding_window_view(arr, 24)[24 * d]
        win = lambda arr, n: sliding_window_view(arr, 24 * n)[24 * (d - (n - 1))]
        C24 = day(C)
        n24 = C24.sum(1)
        out = {"split": split, "y": (day(Fr).sum(1) > 0).astype(int), "day": h0 // 24 + d}

    with tick("D"):
        A = np.bincount(i, weights=a, minlength=H)
        M = np.zeros(H)
        np.maximum.at(M, i, a)
        A24, M24 = day(A), day(M)
        out.update({"amt_sum24": A24.sum(1), "amt_max24": M24.max(1),
                    "amt_mean24": A24.sum(1) / np.maximum(n24, 1),
                    "amt_sum7": win(A, 7).sum(1)})
    with tick("T"):
        out.update({"n24": n24, "max_hour24": C24.max(1), "n7": win(C, 7).sum(1)})
        blocks = C24.reshape(len(d), 4, 6).sum(2)
        for b in range(4):
            out[f"block{b}"] = blocks[:, b]
    with tick("R"):
        wu = C[: 24 * warm].reshape(warm, 24)
        prof = wu.sum(0) + 0.5
        prof = prof / prof.sum()
        daily = wu.sum(1)
        mu, sd = daily.mean(), daily.std()
        e24 = mu * prof
        out["dev_l1"] = np.abs(C24 - e24).sum(1)
        out["dev_z"] = (n24 - mu) / (sd + 1.0)
        out["dev_nll"] = -(C24 * np.log(prof)).sum(1) / np.maximum(n24, 1)
    with tick("S"):
        for n in sp.WINDOWS:
            X = win(C, n)
            out.update(sp.spectral(X - X.mean(1, keepdims=True), f"raw{n}", n))
            out.update(sp.spectral(X - np.tile(mu * prof, n), f"res{n}", n))

    di = (i // 24)
    rows = g.index.to_numpy()
    nd = D

    def dsum(v):
        return np.bincount(di, weights=np.nan_to_num(v), minlength=nd)[d]

    def dmax(v):
        m = np.full(nd, -np.inf)
        np.maximum.at(m, di, np.where(np.isnan(v), -np.inf, v))
        m = m[d]
        return np.where(np.isinf(m), np.nan, m)

    def dmin(v):
        m = np.full(nd, np.inf)
        np.minimum.at(m, di, np.where(np.isnan(v), np.inf, v))
        m = m[d]
        return np.where(np.isinf(m), np.nan, m)

    def dmean(v):
        ok = ~np.isnan(v)
        s = np.bincount(di[ok], weights=v[ok], minlength=nd)[d]
        c = np.bincount(di[ok], minlength=nd)[d]
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)

    with tick("C"):
        if tag == "sparkov":
            nm = dsum(ctx["new_merch"][rows])
            out.update({"ctx_new_merch": nm, "ctx_new_cat": dsum(ctx["new_cat"][rows]),
                        "ctx_frac_new_merch": nm / np.maximum(n24, 1),
                        "ctx_dist_max": dmax(ctx["dist"][rows]),
                        "ctx_dist_mean": dmean(ctx["dist"][rows])})
        else:
            out.update({"ctx_new_prod": dsum(ctx["new_prod"][rows]),
                        "ctx_new_pemail": dsum(ctx["new_pemail"][rows]),
                        "ctx_new_remail": dsum(ctx["new_remail"][rows]),
                        "ctx_mismatch": dsum(ctx["mismatch"][rows]),
                        "ctx_dist_max": dmax(ctx["dist"][rows]),
                        "ctx_new_device": dsum(ctx["new_device"][rows]),
                        "ctx_new_os": dsum(ctx["new_os"][rows]),
                        "ctx_new_browser": dsum(ctx["new_browser"][rows]),
                        "ctx_mobile": dsum(ctx["mobile"][rows])})
    with tick("G"):
        la = np.log1p(stru["deg_a"][rows])
        out.update({"str_a_min": dmin(la), "str_a_max": dmax(la), "str_a_mean": dmean(la)})
        if "deg_b" in stru:
            lb = np.log1p(stru["deg_b"][rows])
            out.update({"str_b_max": dmax(lb), "str_b_mean": dmean(lb)})
        if "deg_c" in stru:
            lc = np.log1p(stru["deg_c"][rows])
            out.update({"str_c_max": dmax(lc), "str_c_mean": dmean(lc)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sparkov", "ieee"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--first-only", action="store_true",
                    help="keep, per entity, only the windows up to its first positive window "
                         "(robustness to label propagation after a chargeback)")
    ap.add_argument("--grid", type=int, choices=range(len(sp.GRID)),
                    help="fix the tree size to this GRID index instead of selecting it on validation")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.dataset

    df, cfg = load(tag, args.data)
    n_ent_all, n_fraud_all = df.entity.nunique(), int(df.y.sum())
    span = df.groupby("entity").t.agg(["min", "max"])
    ok = span.index[(span["max"] - span["min"]) / 86400 > cfg["warmup"]]
    df = df[df.entity.isin(ok)].sort_values(["entity", "t"], kind="stable").reset_index(drop=True)
    print(f"[{tag}] entities: {n_ent_all} total, {len(ok)} with history > warmup "
          f"({cfg['warmup']} d); fraud transactions covered: {int(df.y.sum())}/{n_fraud_all}",
          flush=True)

    ctx, stru = transaction_context(tag, df)
    parts = []
    for ent, g in df.groupby("entity", sort=False):
        r = entity_rows(g, cfg, ctx, stru, tag)
        if r is not None:
            r.insert(0, "entity", ent)
            parts.append(r)
    data = pd.concat(parts, ignore_index=True)
    del parts, ctx, stru, df
    # float32 halves memory (needed for IEEE-CIS on 16 GB). It changes the bin edges of
    # the tree classifier slightly, so results differ a little from a float64 run; the
    # Sparkov results in results/ablation were produced before this change, in float64.
    fcols = data.select_dtypes("float64").columns
    data[fcols] = data[fcols].astype(np.float32)
    if args.first_only:
        first = data[data.y == 1].groupby("entity").day.min()
        lim = data.entity.map(first).fillna(np.inf)
        print(f"  first-only: {int((data.day > lim).sum())} windows after the first positive "
              f"of their entity removed", flush=True)
        data = data[data.day <= lim].reset_index(drop=True)
    n_win = len(data)
    tr, va, te = (data[data.split == s].reset_index(drop=True) for s in (0, 1, 2))
    for name, s in (("train", tr), ("val", va), ("test", te)):
        print(f"  {name}: {len(s)} windows, {int(s.y.sum())} positives ({s.y.mean():.4f}), "
              f"{s.entity.nunique()} entities", flush=True)

    cols = {
        "D": ["amt_sum24", "amt_max24", "amt_mean24", "amt_sum7"],
        "T": ["n24", "max_hour24", "n7", "block0", "block1", "block2", "block3"],
        "R": ["dev_l1", "dev_z", "dev_nll"],
        "C": [c for c in data.columns if c.startswith("ctx_")],
        "G": [c for c in data.columns if c.startswith("str_")],
    }
    spec = lambda n: [c for c in data.columns if c.startswith((f"raw{n}_", f"res{n}_"))]

    def colset(fams, n):
        out = []
        for f_ in fams:
            out += spec(n) if f_ == "S" else cols[f_]
        return out

    sets = {f_: [f_] for f_ in FAMS}
    sets["DT"] = ["D", "T"]
    sets["ALL"] = list(FAMS)
    for f_ in FAMS:
        sets[f"ALL-{f_}"] = [x for x in FAMS if x != f_]

    sel_rows, chosen = [], {}
    for name, fams in sets.items():
        best = None
        for n in (sp.WINDOWS if "S" in fams else (None,)):
            for gi, params in enumerate(sp.GRID):
                if args.grid is not None and gi != args.grid:
                    continue
                s = sp.fit_score(colset(fams, n), params, tr, va)
                a_ = average_precision_score(va.y, s)
                sel_rows.append({"set": name, "window_days": n, "grid": gi, "val_AUPRC": a_})
                if best is None or a_ > best[0]:
                    best = (a_, n, gi)
        chosen[name] = best
        print(f"  {name}: val AUPRC {best[0]:.4f} (window {best[1]}, grid {best[2]})", flush=True)
    pd.DataFrame(sel_rows).to_csv(outdir / f"{tag}_validation.csv", index=False)

    trva = pd.concat([tr, va], ignore_index=True)
    scores = {}
    for name, (_, n, gi) in chosen.items():
        t0 = time.perf_counter()
        scores[name] = sp.fit_score(colset(sets[name], n), sp.GRID[gi], trva, te)
        T[f"fit+infer {name}"] = time.perf_counter() - t0

    y = te.y.to_numpy()
    groups = te.groupby("entity").indices
    ents = list(groups.keys())
    rng = np.random.default_rng(0)
    boot = {k: [] for k in sets}
    for _ in range(args.boot):
        idx = np.concatenate([groups[ents[j]] for j in rng.integers(0, len(ents), len(ents))])
        if y[idx].sum() == 0:
            continue
        for k in sets:
            boot[k].append(average_precision_score(y[idx], scores[k][idx]))
    boot = {k: np.array(v) for k, v in boot.items()}

    rows = []
    for k in sets:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        rows.append({"dataset": tag, "set": k, "n_features": len(colset(sets[k], chosen[k][1] or 3)),
                     "window_days": chosen[k][1], "grid": chosen[k][2],
                     "val_AUPRC": chosen[k][0], "test_AUPRC": average_precision_score(y, scores[k]),
                     "ci_lo": lo, "ci_hi": hi, "test_AUROC": roc_auc_score(y, scores[k]),
                     "recall@1%FPR": sp.recall_at_fpr(y, scores[k]),
                     "prevalence": y.mean()})
    res = pd.DataFrame(rows)
    res.to_csv(outdir / f"{tag}_test.csv", index=False)

    comps = [("ALL", f"ALL-{f_}") for f_ in FAMS] + [("ALL", "DT"), ("ALL-S", "ALL")]
    crow = []
    for a_, b_ in comps:
        diff = boot[a_] - boot[b_]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        crow.append({"dataset": tag, "comparison": f"{a_} vs {b_}",
                     "dAUPRC": average_precision_score(y, scores[a_])
                               - average_precision_score(y, scores[b_]),
                     "ci_lo": lo, "ci_hi": hi})
    comp = pd.DataFrame(crow)
    comp.to_csv(outdir / f"{tag}_comparisons.csv", index=False)

    tm = [{"stage": k, "seconds": v, "n_windows": n_win, "us_per_window": 1e6 * v / n_win}
          for k, v in T.items()]
    for f_ in ("C", "G"):
        tot = T[f"{f_}_prep"] + T[f_]
        tm.append({"stage": f"{f_} total", "seconds": tot, "n_windows": n_win,
                   "us_per_window": 1e6 * tot / n_win})
    tm = pd.DataFrame(tm)
    tm.to_csv(outdir / f"{tag}_timing.csv", index=False)

    fmt = lambda v: f"{v:.4f}"
    print("\n" + res.to_string(index=False, float_format=fmt))
    print("\n" + comp.to_string(index=False, float_format=fmt))
    print("\n" + tm.to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
