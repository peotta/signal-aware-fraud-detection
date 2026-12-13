
# ==================================================
# SYNTHETIC FRAUD SCENARIO ASSEMBLY
# ==================================================

import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
RESULTS_DIR = PROJECT_ROOT / "results"

# --------------------------------------------------
# 1. LOAD BASELINE AND INJECTED DATA
# --------------------------------------------------

transactions_base = pd.read_csv(
    DATA_DIR / "transactions_base.csv"
)

activities_base = pd.read_csv(
    DATA_DIR / "account_activity_base.csv"
)

scenario_plan = pd.read_csv(
    RESULTS_DIR / "scenario_plan.csv"
)

s1_transactions = pd.read_csv(
    RESULTS_DIR / "s1_injected_transactions_preview.csv"
)

s1_activities = pd.read_csv(
    RESULTS_DIR / "s1_injected_activities_preview.csv"
)

s2_transactions = pd.read_csv(
    RESULTS_DIR / "s2_injected_transactions_preview.csv"
)

s2_activities = pd.read_csv(
    RESULTS_DIR / "s2_injected_activities_preview.csv"
)

s3_transactions = pd.read_csv(
    RESULTS_DIR / "s3_injected_transactions_preview.csv"
)

s3_activities = pd.read_csv(
    RESULTS_DIR / "s3_injected_activities_preview.csv"
)

# --------------------------------------------------
# 2. DEFINE SCENARIO METADATA
# --------------------------------------------------

scenario_types = {
    "S1": "unusual_account_access",
    "S2": "beneficiary_manipulation",
    "S3": "transaction_burst"
}

def assign_metadata(df, scenario_id, event_roles):

    df = df.copy()

    df["is_injected"] = True
    df["synthetic_fraud_label"] = 1
    df["scenario_id"] = scenario_id
    df["scenario_type"] = scenario_types[scenario_id]

    df["episode_id"] = (
        "EP_" + scenario_id + "_" + df["account_id"].astype(str)
    )

    df["event_role"] = df["activity_type"].map(event_roles) \
        if "activity_type" in df.columns \
        else df["transaction_type"].map(event_roles)

    if df["event_role"].isna().any():
        raise ValueError(
            f"Unmapped event roles found for {scenario_id}"
        )

    return df


# --------------------------------------------------
# 3. ASSIGN S1 METADATA
# --------------------------------------------------

s1_transactions = assign_metadata(
    s1_transactions,
    "S1",
    {
        "payment": "financial_execution",
        "transfer": "financial_execution",
        "purchase": "financial_execution"
    }
)

s1_activities = assign_metadata(
    s1_activities,
    "S1",
    {
        "login": "initial_access",
        "balance_inquiry": "account_exploration"
    }
)


# --------------------------------------------------
# 4. ASSIGN S2 METADATA
# --------------------------------------------------

s2_transactions = assign_metadata(
    s2_transactions,
    "S2",
    {
        "payment": "financial_execution",
        "transfer": "financial_execution",
        "purchase": "financial_execution"
    }
)

s2_activities = assign_metadata(
    s2_activities,
    "S2",
    {
        "login": "session_start",
        "beneficiary_add": "beneficiary_addition"
    }
)


# --------------------------------------------------
# 5. ASSIGN S3 METADATA
# --------------------------------------------------

s3_transactions = assign_metadata(
    s3_transactions,
    "S3",
    {
        "payment": "transaction_burst",
        "transfer": "transaction_burst",
        "purchase": "transaction_burst"
    }
)

s3_activities = assign_metadata(
    s3_activities,
    "S3",
    {
        "login": "session_start"
    }
)


# --------------------------------------------------
# 6. LABEL BASELINE DATA
# --------------------------------------------------

def label_baseline(df):

    df = df.copy()

    df["is_injected"] = False
    df["synthetic_fraud_label"] = 0
    df["scenario_id"] = pd.NA
    df["scenario_type"] = pd.NA
    df["episode_id"] = pd.NA
    df["event_role"] = pd.NA

    return df


transactions_base = label_baseline(transactions_base)
activities_base = label_baseline(activities_base)


# --------------------------------------------------
# 7. ASSEMBLE TRANSACTION DATASET
# --------------------------------------------------

transactions_final = pd.concat(
    [
        transactions_base,
        s1_transactions,
        s2_transactions,
        s3_transactions
    ],
    ignore_index=True
)

transactions_final["timestamp"] = pd.to_datetime(
    transactions_final["timestamp"]
)

transactions_final = transactions_final.sort_values(
    ["timestamp", "account_id"]
).reset_index(drop=True)


# --------------------------------------------------
# 8. ASSEMBLE ACCOUNT ACTIVITY DATASET
# --------------------------------------------------

activities_final = pd.concat(
    [
        activities_base,
        s1_activities,
        s2_activities,
        s3_activities
    ],
    ignore_index=True
)

activities_final["timestamp"] = pd.to_datetime(
    activities_final["timestamp"]
)

activities_final = activities_final.sort_values(
    ["timestamp", "account_id"]
).reset_index(drop=True)


# --------------------------------------------------
# 9. CREATE EPISODE-LEVEL GROUND TRUTH
# --------------------------------------------------

ground_truth = scenario_plan.copy()

ground_truth["episode_id"] = (
    "EP_" + ground_truth["scenario_id"]
    + "_" + ground_truth["account_id"].astype(str)
)

ground_truth["synthetic_fraud_label"] = 1
ground_truth["is_injected"] = True

ground_truth["injected_transaction_count"] = (
    ground_truth["account_id"].map(
        transactions_final.groupby("account_id")[
            "is_injected"
        ].sum()
    )
)

ground_truth["injected_activity_count"] = (
    ground_truth["account_id"].map(
        activities_final.groupby("account_id")[
            "is_injected"
        ].sum()
    )
)

# Restrict episode counts to the matching scenario.
ground_truth["injected_transaction_count"] = (
    ground_truth.apply(
        lambda row: transactions_final.loc[
            transactions_final["episode_id"] == row["episode_id"]
        ].shape[0],
        axis=1
    )
)

ground_truth["injected_activity_count"] = (
    ground_truth.apply(
        lambda row: activities_final.loc[
            activities_final["episode_id"] == row["episode_id"]
        ].shape[0],
        axis=1
    )
)


# --------------------------------------------------
# 10. VALIDATION
# --------------------------------------------------

assert len(ground_truth) == 15

assert ground_truth["account_id"].nunique() == 15
assert ground_truth["episode_id"].nunique() == 15

assert transactions_final["transaction_id"].is_unique
assert activities_final["event_id"].is_unique

assert transactions_final["is_injected"].sum() == (
    len(s1_transactions)
    + len(s2_transactions)
    + len(s3_transactions)
)

assert activities_final["is_injected"].sum() == (
    len(s1_activities)
    + len(s2_activities)
    + len(s3_activities)
)

assert transactions_final["synthetic_fraud_label"].sum() == (
    transactions_final["is_injected"].sum()
)

assert activities_final["synthetic_fraud_label"].sum() == (
    activities_final["is_injected"].sum()
)

assert set(
    transactions_final.loc[
        transactions_final["is_injected"],
        "episode_id"
    ]
) == set(ground_truth["episode_id"])

assert set(
    activities_final.loc[
        activities_final["is_injected"],
        "episode_id"
    ]
) == set(ground_truth["episode_id"])

assert transactions_final.loc[
    transactions_final["is_injected"],
    "event_role"
].notna().all()

assert activities_final.loc[
    activities_final["is_injected"],
    "event_role"
].notna().all()

assert transactions_final.loc[
    ~transactions_final["is_injected"],
    "scenario_id"
].isna().all()

assert activities_final.loc[
    ~activities_final["is_injected"],
    "scenario_id"
].isna().all()

# --------------------------------------------------
# 11. EXPORT
# --------------------------------------------------

transactions_path = (
    RESULTS_DIR / "transactions_synthetic_scenarios.csv"
)

activities_path = (
    RESULTS_DIR / "account_activity_synthetic_scenarios.csv"
)

ground_truth_path = (
    RESULTS_DIR / "scenario_ground_truth.csv"
)

transactions_final.to_csv(
    transactions_path,
    index=False
)

activities_final.to_csv(
    activities_path,
    index=False
)

ground_truth.to_csv(
    ground_truth_path,
    index=False
)


# --------------------------------------------------
# 12. REPORT
# --------------------------------------------------

print("\nSCENARIO ASSEMBLY COMPLETED")
print("=" * 60)

print("\nTRANSACTIONS")
print("Total:", len(transactions_final))
print("Injected:", transactions_final["is_injected"].sum())
print(
    "Positive labels:",
    transactions_final["synthetic_fraud_label"].sum()
)

print("\nACCOUNT ACTIVITIES")
print("Total:", len(activities_final))
print("Injected:", activities_final["is_injected"].sum())
print(
    "Positive labels:",
    activities_final["synthetic_fraud_label"].sum()
)

print("\nGROUND TRUTH")
print("Episodes:", len(ground_truth))

print("\nSCENARIO TRANSACTION COUNTS")
print(
    transactions_final.loc[
        transactions_final["is_injected"]
    ].groupby("scenario_id").size()
)

print("\nSCENARIO ACTIVITY COUNTS")
print(
    activities_final.loc[
        activities_final["is_injected"]
    ].groupby("scenario_id").size()
)

print("\nEXPORTED FILES")
print(transactions_path)
print(activities_path)
print(ground_truth_path)

print("\nALL ASSEMBLY VALIDATIONS PASSED")
