
import pandas as pd

# ============================================================
# 1. LOAD SESSION-LEVEL FEATURES
# ============================================================

features = pd.read_csv("results/session_features.csv")

# Distinguish non-injected sessions from the three scenarios
features["analysis_group"] = (
    features["scenario_type"].fillna("non_injected")
)

print("\nSESSION COUNTS")
print(
    features["analysis_group"]
    .value_counts()
    .to_string()
)

# ============================================================
# 2. DESCRIPTIVE COMPARISON OF NUMERIC FEATURES
# ============================================================

numeric_features = [
    # Activity volume
    "transaction_count",
    "activity_count",

    # Temporal signals
    "mean_inter_transaction_minutes",
    "min_inter_transaction_minutes",
    "max_transactions_10min",
    "baseline_max_transactions_10min",
    "transactions_10min_excess_vs_baseline",
    "login_to_first_transaction_minutes",

    # Distributional signals
    "amount_mean",
    "amount_std",
    "amount_mean_deviation_baseline_sd",
    "transaction_type_mean_absolute_deviation",

    # Structural signals
    "distinct_counterparty_count",
    "new_counterparty_count",
    "beneficiary_add_count",
]

for column in numeric_features:
    features[column] = pd.to_numeric(
        features[column], errors="coerce"
    )

summary = (
    features
    .groupby("analysis_group")[numeric_features]
    .agg(["count", "median", "mean", "min", "max"])
)

print("\nNUMERIC FEATURE COMPARISON")
print(summary.to_string())

# ============================================================
# 3. CONTEXTUAL AND STRUCTURAL INDICATORS
# ============================================================

indicator_features = [
    "new_device_id",
    "new_ip_address",
    "new_network_type",
    "new_channel",
    "new_location_id",
    "beneficiary_add_before_transfer_match",
]

for column in indicator_features:
    features[column] = pd.to_numeric(
        features[column], errors="coerce"
    )

indicator_summary = (
    features
    .groupby("analysis_group")[indicator_features]
    .agg(["count", "mean"])
)

print("\nINDICATOR FREQUENCIES")
print(indicator_summary.to_string())
