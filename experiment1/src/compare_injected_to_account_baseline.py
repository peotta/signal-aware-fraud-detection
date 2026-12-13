
import pandas as pd

# ============================================================
# 1. LOAD SESSION FEATURES
# ============================================================

df = pd.read_csv("results/session_features.csv")

df["session_start"] = pd.to_datetime(df["session_start"])

injected = df[df["is_injected"] == True].copy()

baseline = df[
    (df["is_injected"] == False)
    & (df["session_start"] < "2026-01-21")
].copy()

# ============================================================
# 2. FEATURES FOR ACCOUNT-LEVEL COMPARISON
# ============================================================

comparison_features = [
    "transaction_count",
    "activity_count",
    "session_duration_minutes",
    "max_transactions_10min",
    "mean_inter_transaction_minutes",
    "login_to_first_transaction_minutes",
    "amount_mean_deviation_baseline_sd",
    "transaction_type_mean_absolute_deviation",
    "distinct_counterparty_count",
    "new_counterparty_count",
    "beneficiary_add_count",
]

# ============================================================
# 3. COMPARE EACH INJECTED SESSION WITH ITS ACCOUNT BASELINE
# ============================================================

results = []

for _, session in injected.iterrows():

    account_baseline = baseline[
        baseline["account_id"] == session["account_id"]
    ]

    for feature in comparison_features:

        reference = pd.to_numeric(
            account_baseline[feature],
            errors="coerce"
        ).dropna()

        observed = pd.to_numeric(
            pd.Series([session[feature]]),
            errors="coerce"
        ).iloc[0]

        if reference.empty or pd.isna(observed):
            continue

        results.append({
            "scenario_type": session["scenario_type"],
            "account_id": session["account_id"],
            "session_id": session["session_id"],
            "feature": feature,
            "injected_value": observed,
            "baseline_session_count": len(reference),
            "baseline_median": reference.median(),
            "baseline_p95": reference.quantile(0.95),
            "baseline_max": reference.max(),
            "baseline_percentile": (
                reference <= observed
            ).mean()
        })

comparison = pd.DataFrame(results)

comparison.to_csv(
    "results/account_baseline_comparison.csv",
    index=False
)

print("\nACCOUNT-LEVEL BASELINE COMPARISON")
print(comparison.to_string(index=False))

print("\nRESULTS SAVED:")
print("results/account_baseline_comparison.csv")


# ============================================================
# 4. SCENARIO-SPECIFIC CONTEXTUAL AND RELATIONAL EVIDENCE
# ============================================================

signal_features = [
    "new_device_id",
    "new_ip_address",
    "new_network_type",
    "new_channel",
    "new_location_id",
    "beneficiary_add_before_transfer_match",
]

print("\nSCENARIO-SPECIFIC SIGNAL EVIDENCE")

for scenario, group in injected.groupby("scenario_type"):

    print(f"\n{scenario}")

    for feature in signal_features:

        values = group[feature].dropna()

        if values.empty:
            continue

        positive = values.astype(bool).sum()

        print(
            f"{feature}: "
            f"{positive}/{len(values)} "
            f"({positive / len(values):.0%})"
        )
