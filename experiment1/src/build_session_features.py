
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS AND INPUTS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

TRANSACTIONS_FILE = RESULTS / "transactions_synthetic_scenarios.csv"
ACTIVITIES_FILE = RESULTS / "account_activity_synthetic_scenarios.csv"
OUTPUT_FILE = RESULTS / "session_features.csv"

BASELINE_END = pd.Timestamp("2026-01-21 00:00:00")


# ============================================================
# 2. LOAD DATA
# ============================================================

transactions = pd.read_csv(TRANSACTIONS_FILE)
activities = pd.read_csv(ACTIVITIES_FILE)

transactions["timestamp"] = pd.to_datetime(transactions["timestamp"])
activities["timestamp"] = pd.to_datetime(activities["timestamp"])

# Every transaction session should also have account activity.
transaction_sessions = set(transactions["session_id"])
activity_sessions = set(activities["session_id"])

assert transaction_sessions.issubset(activity_sessions), (
    "Some transaction sessions are missing from the activity stream."
)


# ============================================================
# 3. PREPARE BASELINE REFERENCE STATISTICS
# ============================================================

baseline_transactions = transactions[
    (transactions["timestamp"] < BASELINE_END)
    & (~transactions["is_injected"])
].copy()

baseline_amount_stats = (
    baseline_transactions
    .groupby("account_id")["amount"]
    .agg(
        baseline_amount_mean="mean",
        baseline_amount_std="std",
        baseline_amount_median="median",
        baseline_transaction_count="count"
    )
)

TRANSACTION_TYPES = ["payment", "transfer", "purchase"]

baseline_type_counts = (
    pd.crosstab(
        baseline_transactions["account_id"],
        baseline_transactions["transaction_type"],
        normalize="index"
    )
    .reindex(columns=TRANSACTION_TYPES, fill_value=0)
)

baseline_type_counts.columns = [
    f"baseline_share_{column}"
    for column in baseline_type_counts.columns
]

# Baseline maximum transaction count in rolling 10-minute windows
baseline_max_transactions_10min = {}

for account_id, account_tx in baseline_transactions.groupby("account_id"):

    account_tx = account_tx.sort_values("timestamp").copy()

    rolling_counts = (
        account_tx
        .set_index("timestamp")["transaction_id"]
        .rolling("10min")
        .count()
    )

    baseline_max_transactions_10min[account_id] = int(
        rolling_counts.max()
    )


# ============================================================
# 4. BUILD SESSION-LEVEL FEATURES
# ============================================================

session_ids = (
    activities.groupby("session_id")["timestamp"]
    .min()
    .sort_values()
    .index.tolist()
)

feature_rows = []

# Track previously observed context and counterparties per account.
seen_context = {}
seen_counterparties = {}

for session_id in session_ids:

    tx = transactions[
        transactions["session_id"] == session_id
    ].sort_values("timestamp").copy()

    act = activities[
        activities["session_id"] == session_id
    ].sort_values("timestamp").copy()

    account_ids = set(act["account_id"]) | set(tx["account_id"])
    assert len(account_ids) == 1, (
        f"Session {session_id} contains multiple accounts."
    )

    account_id = next(iter(account_ids))

    # Combine event timestamps to establish session boundaries.
    event_times = pd.concat(
        [act["timestamp"], tx["timestamp"]],
        ignore_index=True
    ).sort_values()

    session_start = event_times.min()
    session_end = event_times.max()

    # Use the earliest activity to represent session context.
    context = act.iloc[0]

    context_fields = [
        "device_id",
        "ip_address",
        "network_type",
        "channel",
        "location_id"
    ]

    for field in context_fields:
        values = set(act[field].dropna()) | set(tx[field].dropna())
        assert len(values) <= 1, (
            f"Inconsistent {field} in session {session_id}: {values}"
        )

    # --------------------------------------------------------
    # TEMPORAL FEATURES
    # --------------------------------------------------------

    transaction_times = tx["timestamp"].sort_values()

    if len(transaction_times) >= 2:
        intervals = (
            transaction_times.diff()
            .dropna()
            .dt.total_seconds()
            / 60
        )

        mean_inter_transaction_minutes = intervals.mean()
        min_inter_transaction_minutes = intervals.min()

        rolling_counts = (
            tx.set_index("timestamp")["transaction_id"]
            .rolling("10min")
            .count()
        )

        max_transactions_10min = int(rolling_counts.max())

    else:
        mean_inter_transaction_minutes = np.nan
        min_inter_transaction_minutes = np.nan
        max_transactions_10min = len(tx)

    baseline_max_10min = baseline_max_transactions_10min.get(
        account_id, np.nan
    )

    transactions_10min_excess_vs_baseline = (
        max_transactions_10min - baseline_max_10min
        if pd.notna(baseline_max_10min)
        else np.nan
    )

    login_times = act.loc[
        act["activity_type"] == "login", "timestamp"
    ]

    if len(login_times) and len(tx):
        login_to_first_transaction_minutes = (
            tx["timestamp"].min() - login_times.min()
        ).total_seconds() / 60
    else:
        login_to_first_transaction_minutes = np.nan

    session_duration_minutes = (
        session_end - session_start
    ).total_seconds() / 60

    # --------------------------------------------------------
    # DISTRIBUTIONAL FEATURES
    # --------------------------------------------------------

    if len(tx):
        amount_mean = tx["amount"].mean()
        amount_std = tx["amount"].std()
        amount_min = tx["amount"].min()
        amount_max = tx["amount"].max()
    else:
        amount_mean = np.nan
        amount_std = np.nan
        amount_min = np.nan
        amount_max = np.nan

    if account_id in baseline_amount_stats.index and len(tx):
        baseline_stats = baseline_amount_stats.loc[account_id]

        baseline_mean = baseline_stats["baseline_amount_mean"]
        baseline_std = baseline_stats["baseline_amount_std"]

        if pd.notna(baseline_std) and baseline_std > 0:
            amount_mean_deviation_baseline_sd = (
                amount_mean - baseline_mean
            ) / baseline_std
        else:
            amount_mean_deviation_baseline_sd = np.nan

    else:
        amount_mean_deviation_baseline_sd = np.nan

    transaction_type_shares = (
        tx["transaction_type"].value_counts(normalize=True)
        if len(tx) else pd.Series(dtype=float)
    )

    # Mean absolute difference between session and baseline
    # transaction-type proportions.
    type_deviation = np.nan

    if account_id in baseline_type_counts.index and len(tx):
        baseline_shares = baseline_type_counts.loc[account_id]

        deviations = []

        for column in baseline_type_counts.columns:
            transaction_type = column.replace("baseline_share_", "")
            session_share = transaction_type_shares.get(
                transaction_type, 0.0
            )
            deviations.append(
                abs(session_share - baseline_shares[column])
            )

        type_deviation = float(np.mean(deviations))

    # --------------------------------------------------------
    # STRUCTURAL FEATURES
    # --------------------------------------------------------

    counterparties = set(tx["counterparty_id"].dropna())

    previously_seen_counterparties = seen_counterparties.setdefault(
        account_id, set()
    )

    new_counterparties = (
        counterparties - previously_seen_counterparties
    )

    beneficiary_additions = act.loc[
        act["activity_type"] == "beneficiary_add", 
        ["timestamp", "target_id"]
    ].dropna(subset=["target_id"])

    transfer_events = tx.loc[
        tx["transaction_type"] == "transfer",
        ["timestamp", "counterparty_id"]
    ].dropna(subset=["counterparty_id"])


    beneficiary_add_before_transfer_match = any(
        (
            (beneficiary_additions["target_id"] == transfer["counterparty_id"])
            & (beneficiary_additions["timestamp"] < transfer["timestamp"])
        ).any()
        for _, transfer in transfer_events.iterrows()
    )

    # --------------------------------------------------------
    # CONTEXTUAL FEATURES
    # --------------------------------------------------------

    previously_seen_context = seen_context.setdefault(
        account_id,
        {field: set() for field in context_fields}
    )

    context_novelty = {}

    for field in context_fields:
        current_value = context[field]

        if pd.isna(current_value):
            context_novelty[f"new_{field}"] = np.nan
        elif len(previously_seen_context[field]) == 0:
            # No earlier session exists for comparison.
            context_novelty[f"new_{field}"] = np.nan
        else:
            context_novelty[f"new_{field}"] = (
                current_value not in previously_seen_context[field]
            )

    # --------------------------------------------------------
    # EVALUATION METADATA (NOT MODEL FEATURES)
    # --------------------------------------------------------

    combined_metadata = pd.concat(
        [
            act[[
                "is_injected", "synthetic_fraud_label",
                "scenario_id", "scenario_type",
                "episode_id", "event_role"
            ]],
            tx[[
                "is_injected", "synthetic_fraud_label",
                "scenario_id", "scenario_type",
                "episode_id", "event_role"
            ]]
        ],
        ignore_index=True
    )

    injected = combined_metadata["is_injected"].fillna(False).astype(bool)
    positive_label = combined_metadata[
        "synthetic_fraud_label"
    ].fillna(0).astype(int)

    def unique_metadata(column):
        values = combined_metadata.loc[
            injected, column
        ].dropna().unique()

        assert len(values) <= 1, (
            f"Conflicting {column} values in session {session_id}"
        )

        return values[0] if len(values) else None

    # --------------------------------------------------------
    # ASSEMBLE SESSION ROW
    # --------------------------------------------------------

    row = {
        "session_id": session_id,
        "account_id": account_id,
        "session_start": session_start,
        "session_end": session_end,

        # Event volumes
        "transaction_count": len(tx),
        "activity_count": len(act),
        "failed_login_count": int(
            (act["activity_type"] == "failed_login").sum()
        ),
        "beneficiary_add_count": len(beneficiary_additions),

        # Temporal
        "session_duration_minutes": session_duration_minutes,
        "mean_inter_transaction_minutes":
            mean_inter_transaction_minutes,
        "min_inter_transaction_minutes":
            min_inter_transaction_minutes,
        "max_transactions_10min": max_transactions_10min,
        "baseline_max_transactions_10min": baseline_max_10min,
        "transactions_10min_excess_vs_baseline": transactions_10min_excess_vs_baseline,
        "login_to_first_transaction_minutes": login_to_first_transaction_minutes,

        # Distributional
        "amount_mean": amount_mean,
        "amount_std": amount_std,
        "amount_min": amount_min,
        "amount_max": amount_max,
        "amount_mean_deviation_baseline_sd": amount_mean_deviation_baseline_sd,
        "transaction_type_mean_absolute_deviation": type_deviation,

        # Structural
        "distinct_counterparty_count": len(counterparties),
        "new_counterparty_count": len(new_counterparties),
        "beneficiary_add_before_transfer_match": beneficiary_add_before_transfer_match,

        # Contextual
        **context_novelty,

        # Evaluation metadata
        "is_injected": bool(injected.any()),
        "synthetic_fraud_label": int(positive_label.max()),
        "scenario_id": unique_metadata("scenario_id"),
        "scenario_type": unique_metadata("scenario_type"),
        "episode_id": unique_metadata("episode_id"),
        "event_roles": "|".join(
            sorted(
                combined_metadata.loc[
                    injected, "event_role"
                ].dropna().unique()
            )
        )
    }

    feature_rows.append(row)

    # Update history only AFTER calculating current-session novelty.
    previously_seen_counterparties.update(counterparties)

    for field in context_fields:
        value = context[field]
        if pd.notna(value):
            previously_seen_context[field].add(value)


# ============================================================
# 5. EXPORT FEATURE TABLE
# ============================================================

features = pd.DataFrame(feature_rows)

# Preserve a stable chronological ordering.
features = features.sort_values(
    ["account_id", "session_start"]
).reset_index(drop=True)

features.to_csv(OUTPUT_FILE, index=False)

# ============================================================
# 6. BASIC VALIDATION AND SUMMARY
# ============================================================

assert features["session_id"].is_unique
assert len(features) == len(activity_sessions)
assert features["synthetic_fraud_label"].sum() == 15
assert features["is_injected"].sum() == 15

assert (
    features.loc[
        features["is_injected"], "episode_id"
    ].nunique() == 15
)

print("\nSESSION FEATURE TABLE CREATED")
print("=" * 55)
print("Rows:", len(features))
print("Columns:", len(features.columns))
print("Accounts:", features["account_id"].nunique())
print("Sessions with transactions:", (features["transaction_count"] > 0).sum())
print("Sessions without transactions:", (features["transaction_count"] == 0).sum())
print("Injected sessions:", int(features["is_injected"].sum()))
print("Positive labels:", int(features["synthetic_fraud_label"].sum()))

print("\nSCENARIO COUNTS")
print(
    features.loc[features["is_injected"]]
    .groupby("scenario_id")
    .size()
)

print("\nFEATURE COLUMNS")
print(features.columns.tolist())

print("\nEXPORTED FILE")
print(OUTPUT_FILE)

print("\nALL SESSION FEATURE VALIDATIONS PASSED")
