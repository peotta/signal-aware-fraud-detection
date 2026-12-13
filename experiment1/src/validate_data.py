
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
CONFIG_PATH = PROJECT_ROOT / "config" / "experiment_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

accounts = pd.read_csv(DATA_DIR / "accounts.csv")
transactions = pd.read_csv(DATA_DIR / "transactions_base.csv")
activities = pd.read_csv(DATA_DIR / "account_activity_base.csv")
networks = pd.read_csv(DATA_DIR / "network_registry.csv")


def check(condition, message):
    if not condition:
        raise AssertionError(f"FAILED: {message}")
    print(f"PASSED: {message}")


print("\nINDEPENDENT DATA QUALITY VALIDATION")
print("====================================")

# 1. Record identifiers
check(
    accounts["account_id"].is_unique,
    "Account IDs are unique"
)
check(
    transactions["transaction_id"].is_unique,
    "Transaction IDs are unique"
)
check(
    activities["event_id"].is_unique,
    "Activity event IDs are unique"
)

# 2. Account references
valid_accounts = set(accounts["account_id"])

check(
    set(transactions["account_id"]).issubset(valid_accounts),
    "All transactions reference existing accounts"
)
check(
    set(activities["account_id"]).issubset(valid_accounts),
    "All activities reference existing accounts"
)

# 3. Session references
transaction_sessions = set(transactions["session_id"])
activity_sessions = set(activities["session_id"])

check(
    transaction_sessions.issubset(activity_sessions),
    "Every transaction session appears in the activity stream"
)

# 4. Network references
valid_ips = set(networks["ip_address"])

check(
    set(transactions["ip_address"]).issubset(valid_ips),
    "All transaction IPs exist in the network registry"
)
check(
    set(activities["ip_address"]).issubset(valid_ips),
    "All activity IPs exist in the network registry"
)

# 5. Activity type coverage
expected_types = {
    "login",
    "failed_login",
    "balance_inquiry",
    "limit_inquiry",
    "beneficiary_view",
    "beneficiary_add",
    "statement_view",
    "device_registration",
}

observed_types = set(activities["activity_type"])

check(
    expected_types == observed_types,
    "All eight expected activity types are represented"
)

# 5.1 Target ID consistency

target_required_types = {
    "beneficiary_view",
    "beneficiary_add",
}

target_required = activities["activity_type"].isin(
    target_required_types
)

check(
    activities["target_id"].notna().equals(target_required),
    "Target IDs are populated only for beneficiary-related activities"
)

# 5.2 Target ID references

valid_counterparties = {
    f"CP_{i:03d}"
    for i in range(1, config["n_counterparties"] + 1)
}

observed_targets = set(
    activities["target_id"].dropna()
)

check(
    observed_targets
    and observed_targets.issubset(valid_counterparties),
    "All activity target IDs reference existing counterparties"
)

# 6. Exactly one login per session
login_events = activities[
    activities["activity_type"] == "login"
]

login_counts = login_events.groupby("session_id").size()

check(
    (login_counts == 1).all()
    and len(login_counts) == activities["session_id"].nunique(),
    "Every session has exactly one login event"
)

# 7. Login precedes all other events in each session
login_times = (
    login_events.set_index("session_id")["timestamp"]
)

activity_times = activities.copy()
activity_times["login_timestamp"] = (
    activity_times["session_id"].map(login_times)
)

activity_times["timestamp"] = pd.to_datetime(
    activity_times["timestamp"]
)
activity_times["login_timestamp"] = pd.to_datetime(
    activity_times["login_timestamp"]
)

check(
    (
        activity_times["timestamp"]
        >= activity_times["login_timestamp"]
    ).all(),
    "All account activities occur at or after session login"
)

transaction_times = transactions.copy()
transaction_times["timestamp"] = pd.to_datetime(
    transaction_times["timestamp"]
)
transaction_times["login_timestamp"] = (
    transaction_times["session_id"].map(login_times)
)
transaction_times["login_timestamp"] = pd.to_datetime(
    transaction_times["login_timestamp"]
)

check(
    (
        transaction_times["timestamp"]
        >= transaction_times["login_timestamp"]
    ).all(),
    "All transactions occur at or after session login"
)

# 8. Session context consistency
context_fields = [
    "account_id",
    "device_id",
    "channel",
    "location_id",
    "ip_address",
    "network_type",
    "asn_id",
]

combined = pd.concat(
    [
        transactions[["session_id"] + context_fields],
        activities[["session_id"] + context_fields],
    ],
    ignore_index=True,
)

session_variation = (
    combined.groupby("session_id")[context_fields]
    .nunique()
)

check(
    (session_variation <= 1).all().all(),
    "Session context is consistent across both event streams"
)

# 9. Temporal integrity

transactions_temporal = transactions[
    ["session_id", "timestamp"]
].copy()

transactions_temporal["event_source"] = "transaction"

activities_temporal = activities[
    ["session_id", "timestamp", "activity_type"]
].copy()

activities_temporal["event_source"] = "activity"

combined_timeline = pd.concat(
    [
        transactions_temporal,
        activities_temporal[
            ["session_id", "timestamp", "event_source"]
        ],
    ],
    ignore_index=True
)

combined_timeline["timestamp"] = pd.to_datetime(
    combined_timeline["timestamp"]
)

combined_timeline = combined_timeline.sort_values(
    ["session_id", "timestamp"]
)

# 9.1 Unique timestamps within each session
check(
    not combined_timeline.duplicated(
        ["session_id", "timestamp"]
    ).any(),
    "No duplicate event timestamps within a session"
)

# 9.2 Maximum session duration
session_start_times = (
    login_events.assign(
        timestamp=pd.to_datetime(login_events["timestamp"])
    )
    .groupby("session_id")["timestamp"]
    .first()
)

combined_timeline["login_timestamp"] = (
    combined_timeline["session_id"].map(
        session_start_times
    )
)

combined_timeline["elapsed_seconds"] = (
    combined_timeline["timestamp"]
    - combined_timeline["login_timestamp"]
).dt.total_seconds()

check(
    (combined_timeline["elapsed_seconds"] <= 45 * 60).all(),
    "All session events occur within 45 minutes of login"
)

# 9.3 Interleaving across event streams

stream_switches = (
    combined_timeline.groupby("session_id")["event_source"]
    .apply(lambda x: (x != x.shift()).sum() - 1)
)

sessions_with_interleaving = (
    stream_switches >= 2
).sum()

print(
    f"\nSessions with transaction/activity interleaving: "
    f"{sessions_with_interleaving}"
)

# 10. Missing-value overview
print("\nMissing values by dataset:")
print("\nTransactions:")
print(transactions.isna().sum())

print("\nAccount activities:")
print(activities.isna().sum())

print("\nAccounts:")
print(accounts.isna().sum())

print("\nNetwork registry:")
print(networks.isna().sum())

print("\nALL VALIDATION CHECKS COMPLETED")
