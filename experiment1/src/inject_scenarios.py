
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. LOAD CONFIGURATION AND DEFINE PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "experiment_config.json"
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

scenario_config = config["scenario_injection"]

SCENARIO_SEED = scenario_config["scenario_seed"]
rng = np.random.default_rng(SCENARIO_SEED)

BASELINE_DAYS = config["baseline_days"]
INJECTION_START = scenario_config["start_day"]
INJECTION_END = scenario_config["end_day"]
ACCOUNTS_PER_SCENARIO = scenario_config["accounts_per_scenario"]


# ==================================================
# 2. LOAD BASELINE DATASETS
# ==================================================

accounts = pd.read_csv(DATA_DIR / "accounts.csv")
transactions = pd.read_csv(DATA_DIR / "transactions_base.csv")
activities = pd.read_csv(DATA_DIR / "account_activity_base.csv")
networks = pd.read_csv(DATA_DIR / "network_registry.csv")

transactions["timestamp"] = pd.to_datetime(transactions["timestamp"])
activities["timestamp"] = pd.to_datetime(activities["timestamp"])


# ==================================================
# 3. VALIDATE CONFIGURATION
# ==================================================

assert BASELINE_DAYS + config["injection_days"] == config["n_days"], (
    "Baseline and injection periods must sum to the observation period."
)

assert INJECTION_START == BASELINE_DAYS + 1, (
    "Injection must start immediately after the baseline period."
)

assert INJECTION_END == config["n_days"], (
    "Injection end day must match the observation period."
)

assert INJECTION_START <= INJECTION_END

assert ACCOUNTS_PER_SCENARIO * 3 <= len(accounts), (
    "Not enough accounts for three non-overlapping scenarios."
)

assert not scenario_config["allow_account_overlap"], (
    "This initial implementation requires non-overlapping accounts."
)

assert scenario_config["max_episodes_per_day"] >= 2

print("CONFIGURATION VALIDATION PASSED")


# ==================================================
# 4. VALIDATE BASELINE REFERENCES
# ==================================================

account_ids = set(accounts["account_id"])
counterparty_ids = set(transactions["counterparty_id"].dropna())
device_ids = set(activities["device_id"])
network_ips = set(networks["ip_address"])

assert transactions["account_id"].isin(account_ids).all()
assert activities["account_id"].isin(account_ids).all()

assert activities["ip_address"].isin(network_ips).all()
assert transactions["ip_address"].isin(network_ips).all()

assert transactions["counterparty_id"].isin(counterparty_ids).all()

print("BASELINE REFERENCE VALIDATION PASSED")


# ==================================================
# 5. CALCULATE ACCOUNT BASELINE HISTORIES
# ==================================================

observation_start = min(
    transactions["timestamp"].min().normalize(),
    activities["timestamp"].min().normalize()
)

transactions["day_number"] = (
    transactions["timestamp"].dt.normalize() - observation_start
).dt.days + 1

activities["day_number"] = (
    activities["timestamp"].dt.normalize() - observation_start
).dt.days + 1

baseline_transactions = transactions[
    transactions["day_number"] <= BASELINE_DAYS
].copy()

baseline_activities = activities[
    activities["day_number"] <= BASELINE_DAYS
].copy()

transaction_counts = (
    baseline_transactions.groupby("account_id")
    .size()
    .reindex(accounts["account_id"], fill_value=0)
)

activity_counts = (
    baseline_activities.groupby("account_id")
    .size()
    .reindex(accounts["account_id"], fill_value=0)
)

account_history = pd.DataFrame({
    "account_id": accounts["account_id"],
    "baseline_transactions": transaction_counts.values,
    "baseline_activities": activity_counts.values
})


# ==================================================
# 6. REPORT BASELINE HISTORY
# ==================================================

print("\nBASELINE ACCOUNT HISTORY")
print("Reference period: first", BASELINE_DAYS, "days")

print("\nTransactions per account:")
print(account_history["baseline_transactions"].describe().round(1))

print("\nActivities per account:")
print(account_history["baseline_activities"].describe().round(1))

print("\nAccounts with no baseline transactions:",
      (account_history["baseline_transactions"] == 0).sum())

print("\nAccounts with at least 20 baseline transactions:",
      (account_history["baseline_transactions"] >= 20).sum())

print("\nINJECTION CONFIGURATION")
print("Injection window:", INJECTION_START, "to", INJECTION_END)
print("Accounts per scenario:", ACCOUNTS_PER_SCENARIO)
print("Total scenario accounts:", ACCOUNTS_PER_SCENARIO * 3)
print("Scenario seed:", SCENARIO_SEED)


# ==================================================
# 7. SELECT SCENARIO ACCOUNTS
# ==================================================

MINIMUM_BASELINE_TRANSACTIONS = scenario_config[
    "minimum_baseline_transactions"
]

eligible_accounts = account_history.loc[
    account_history["baseline_transactions"]
    >= MINIMUM_BASELINE_TRANSACTIONS,
    "account_id"
].to_numpy()

required_accounts = ACCOUNTS_PER_SCENARIO * 3

if len(eligible_accounts) < required_accounts:
    raise ValueError(
        "Insufficient eligible accounts for scenario injection."
    )

selected_accounts = rng.choice(
    eligible_accounts,
    size=required_accounts,
    replace=False
)

scenario_definitions = [
    ("S1", "unusual_account_access"),
    ("S2", "beneficiary_manipulation"),
    ("S3", "transaction_burst")
]

scenario_records = []

for index, (scenario_id, scenario_type) in enumerate(
    scenario_definitions
):

    scenario_accounts = selected_accounts[
        index * ACCOUNTS_PER_SCENARIO:
        (index + 1) * ACCOUNTS_PER_SCENARIO
    ]

    for account_id in scenario_accounts:
        scenario_records.append({
            "scenario_id": scenario_id,
            "scenario_type": scenario_type,
            "account_id": str(account_id)
        })


# ==================================================
# 8. DISTRIBUTE SCENARIOS ACROSS INJECTION DAYS
# ==================================================

injection_days = np.arange(
    INJECTION_START,
    INJECTION_END + 1
)

daily_episode_counts = np.ones(
    len(injection_days),
    dtype=int
)

additional_episode_days = rng.choice(
    len(injection_days),
    size=required_accounts - len(injection_days),
    replace=False
)

daily_episode_counts[additional_episode_days] += 1

scheduled_days = np.repeat(
    injection_days,
    daily_episode_counts
)

rng.shuffle(scheduled_days)

for record, day in zip(scenario_records, scheduled_days):
    record["injection_day"] = int(day)


# ==================================================
# 9. VALIDATE AND SAVE SCENARIO PLAN
# ==================================================

scenario_plan = pd.DataFrame(scenario_records)

assert len(scenario_plan) == required_accounts

assert scenario_plan["account_id"].nunique() == required_accounts

assert (
    scenario_plan.groupby("scenario_id")["account_id"].nunique()
    == ACCOUNTS_PER_SCENARIO
).all()

assert scenario_plan["injection_day"].between(
    INJECTION_START,
    INJECTION_END
).all()

daily_schedule = (
    scenario_plan["injection_day"]
    .value_counts()
    .reindex(injection_days, fill_value=0)
)

assert (daily_schedule >= 1).all()
assert (
    daily_schedule <= scenario_config["max_episodes_per_day"]
).all()

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

plan_path = RESULTS_DIR / "scenario_plan.csv"

scenario_plan.to_csv(plan_path, index=False)


# ==================================================
# 10. REPORT SCENARIO PLAN
# ==================================================

print("\nSCENARIO ACCOUNT SELECTION")
print("Eligible accounts:", len(eligible_accounts))
print("Selected accounts:", len(scenario_plan))
print("Distinct accounts:", scenario_plan["account_id"].nunique())

print("\nSCENARIOS")
print(
    scenario_plan.groupby(
        ["scenario_id", "scenario_type"]
    )["account_id"].count().to_string()
)

print("\nINJECTION SCHEDULE")
print(daily_schedule.to_string())

print("\nSCENARIO PLAN")
print(
    scenario_plan.sort_values(
        ["injection_day", "scenario_id"]
    ).to_string(index=False)
)

print("\nScenario plan saved to:", plan_path)


# ==================================================
# 11. SCENARIO S1 — UNUSUAL ACCOUNT ACCESS
# ==================================================

s1_plan = scenario_plan[
    scenario_plan["scenario_id"] == "S1"
].copy()

s1_transactions = []
s1_activities = []

used_s1_devices = set()
used_s1_ips = set()

next_transaction_id = (
    transactions["transaction_id"]
    .str.extract(r"(\d+)$")[0]
    .astype(int)
    .max() + 1
)

next_event_id = (
    activities["event_id"]
    .str.extract(r"(\d+)$")[0]
    .astype(int)
    .max() + 1
)

all_session_ids = pd.concat([
    transactions["session_id"],
    activities["session_id"]
])

next_session_id = (
    all_session_ids
    .str.extract(r"(\d+)$")[0]
    .astype(int)
    .max() + 1
)

for _, scenario in s1_plan.iterrows():

    account_id = scenario["account_id"]
    injection_day = int(scenario["injection_day"])

    # ----------------------------------------------
    # A. Retrieve the account's baseline history
    # ----------------------------------------------

    account_tx = baseline_transactions[
        baseline_transactions["account_id"] == account_id
    ].copy()

    account_act = baseline_activities[
        baseline_activities["account_id"] == account_id
    ].copy()

    if len(account_tx) < MINIMUM_BASELINE_TRANSACTIONS:
        raise ValueError(
            f"Insufficient baseline transactions for {account_id}"
        )

    # ----------------------------------------------
    # B. Select a new-to-account device
    # ----------------------------------------------

    account_devices = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "device_id"
        ]
    ) | set(
        activities.loc[
            activities["account_id"] == account_id,
            "device_id"
        ]
    )

    available_devices = sorted(
        device_ids
        - account_devices
        - used_s1_devices
    )

    if not available_devices:
        raise ValueError(
            f"No available new device for {account_id}"
        )

    device_id = str(rng.choice(available_devices))
    used_s1_devices.add(device_id)

    # ----------------------------------------------
    # C. Select a new-to-account network IP
    # ----------------------------------------------

    account_ips = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "ip_address"
        ]
    ) | set(
        activities.loc[
            activities["account_id"] == account_id,
            "ip_address"
        ]
    )

    available_ips = sorted(
        network_ips
        - account_ips
        - used_s1_ips
    )

    if not available_ips:
        raise ValueError(
            f"No available new network IP for {account_id}"
        )

    selected_ip = str(rng.choice(available_ips))
    used_s1_ips.add(selected_ip)

    network_record = networks.loc[
        networks["ip_address"] == selected_ip
    ].iloc[0]

    network_type = network_record["network_type"]
    asn_id = network_record["asn_id"]

    # ----------------------------------------------
    # D. Preserve ordinary channel and location
    # ----------------------------------------------

    account_context = pd.concat([
        account_tx[["channel", "location_id"]],
        account_act[["channel", "location_id"]]
    ])

    channel = account_context["channel"].mode().iloc[0]
    location_id = account_context["location_id"].mode().iloc[0]

    latitude, longitude = config["location_coordinates"][
        location_id
    ]

    # ----------------------------------------------
    # E. Select ordinary transaction characteristics
    # ----------------------------------------------

    counterparty_id = str(
        rng.choice(
            sorted(account_tx["counterparty_id"].dropna().unique())
        )
    )

    transaction_type = str(
        rng.choice(account_tx["transaction_type"].to_numpy())
    )

    amount = float(
        rng.choice(account_tx["amount"].to_numpy())
    )

    # ----------------------------------------------
    # F. Generate a new session and timestamps
    # ----------------------------------------------

    session_id = f"SES_{next_session_id:06d}"
    next_session_id += 1

    injection_date = (
        observation_start
        + pd.Timedelta(days=injection_day - 1)
    )

    session_start = (
        injection_date
        + pd.Timedelta(hours=int(rng.integers(6, 21)))
        + pd.Timedelta(minutes=int(rng.integers(0, 60)))
    )

    login_time = session_start
    inquiry_time = session_start + pd.Timedelta(minutes=5)
    transaction_time = session_start + pd.Timedelta(minutes=15)

    # ----------------------------------------------
    # G. Create account activity events
    # ----------------------------------------------

    common_context = {
        "account_id": account_id,
        "session_id": session_id,
        "device_id": device_id,
        "channel": channel,
        "location_id": location_id,
        "ip_address": selected_ip,
        "network_type": network_type,
        "asn_id": asn_id,
        "latitude": latitude,
        "longitude": longitude
    }

    s1_activities.append({
        "event_id": f"EVT_{next_event_id:07d}",
        **common_context,
        "timestamp": login_time,
        "activity_type": "login",
        "outcome": "success",
        "target_id": None
    })
    next_event_id += 1

    s1_activities.append({
        "event_id": f"EVT_{next_event_id:07d}",
        **common_context,
        "timestamp": inquiry_time,
        "activity_type": "balance_inquiry",
        "outcome": "success",
        "target_id": None
    })
    next_event_id += 1

    # ----------------------------------------------
    # H. Create financial transaction
    # ----------------------------------------------

    s1_transactions.append({
        "transaction_id": f"TXN_{next_transaction_id:06d}",
        **common_context,
        "timestamp": transaction_time,
        "amount": amount,
        "counterparty_id": counterparty_id,
        "transaction_type": transaction_type
    })
    next_transaction_id += 1


# ==================================================
# 12. VALIDATE AND EXPORT S1 PREVIEW
# ==================================================

s1_transactions_df = pd.DataFrame(s1_transactions)
s1_activities_df = pd.DataFrame(s1_activities)

assert len(s1_transactions_df) == 5
assert len(s1_activities_df) == 10

assert s1_transactions_df["account_id"].nunique() == 5
assert s1_activities_df["account_id"].nunique() == 5

assert s1_transactions_df["session_id"].nunique() == 5
assert s1_activities_df["session_id"].nunique() == 5

assert set(s1_transactions_df["session_id"]) == set(
    s1_activities_df["session_id"]
)

assert s1_activities_df["activity_type"].value_counts().to_dict() == {
    "login": 5,
    "balance_inquiry": 5
}

# Validate that injected devices and IPs are new to each account.
for _, row in s1_plan.iterrows():

    account_id = row["account_id"]

    injected_events = s1_activities_df[
        s1_activities_df["account_id"] == account_id
    ]

    injected_device = injected_events["device_id"].iloc[0]
    injected_ip = injected_events["ip_address"].iloc[0]

    existing_account_devices = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "device_id"
        ]
    ) | set(
        activities.loc[
            activities["account_id"] == account_id,
            "device_id"
        ]
    )

    existing_account_ips = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "ip_address"
        ]
    ) | set(
        activities.loc[
            activities["account_id"] == account_id,
            "ip_address"
        ]
    )

    assert injected_device not in existing_account_devices
    assert injected_ip not in existing_account_ips

assert s1_transactions_df["ip_address"].isin(network_ips).all()

assert s1_activities_df["ip_address"].isin(network_ips).all()

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

s1_transactions_df.to_csv(
    RESULTS_DIR / "s1_injected_transactions_preview.csv",
    index=False
)

s1_activities_df.to_csv(
    RESULTS_DIR / "s1_injected_activities_preview.csv",
    index=False
)

print("\nS1 — UNUSUAL ACCOUNT ACCESS")
print("Accounts:", s1_plan["account_id"].nunique())
print("New sessions:", s1_transactions_df["session_id"].nunique())
print("Injected transactions:", len(s1_transactions_df))
print("Injected account activities:", len(s1_activities_df))
print("New device associations:", len(used_s1_devices))
print("New IP associations:", len(used_s1_ips))
print("S1 injection preview exported successfully.")


# ==================================================
# 13. SCENARIO S2 — BENEFICIARY MANIPULATION
# ==================================================

s2_plan = scenario_plan[
    scenario_plan["scenario_id"] == "S2"
].copy()

s2_transactions = []
s2_activities = []

used_s2_counterparties = set()

# Continue identifiers after baseline and S1.
next_transaction_id = max(
    transactions["transaction_id"].str.extract(r"(\d+)$")[0].astype(int).max(),
    s1_transactions_df["transaction_id"].str.extract(r"(\d+)$")[0].astype(int).max()
) + 1

next_event_id = max(
    activities["event_id"].str.extract(r"(\d+)$")[0].astype(int).max(),
    s1_activities_df["event_id"].str.extract(r"(\d+)$")[0].astype(int).max()
) + 1

next_session_id = max(
    all_session_ids.str.extract(r"(\d+)$")[0].astype(int).max(),
    s1_transactions_df["session_id"].str.extract(r"(\d+)$")[0].astype(int).max()
) + 1


for _, scenario in s2_plan.iterrows():

    account_id = scenario["account_id"]
    injection_day = int(scenario["injection_day"])

    # A. Retrieve account baseline history
    account_tx = baseline_transactions[
        baseline_transactions["account_id"] == account_id
    ].copy()

    account_act = baseline_activities[
        baseline_activities["account_id"] == account_id
    ].copy()

    if len(account_tx) < MINIMUM_BASELINE_TRANSACTIONS:
        raise ValueError(
            f"Insufficient baseline transactions for {account_id}"
        )

    # B. Identify counterparties already associated with the account
    existing_counterparties = set(
        account_tx["counterparty_id"].dropna()
    ) | set(
        account_act.loc[
            account_act["target_id"].notna(),
            "target_id"
        ]
    )

    available_counterparties = sorted(
        counterparty_ids
        - existing_counterparties
        - used_s2_counterparties
    )

    if not available_counterparties:
        raise ValueError(
            f"No available new beneficiary for {account_id}"
        )

    counterparty_id = str(
        rng.choice(available_counterparties)
    )
    used_s2_counterparties.add(counterparty_id)

    # C. Select a familiar baseline session context
    baseline_logins = account_act[
        account_act["activity_type"] == "login"
    ].copy()

    if baseline_logins.empty:
        raise ValueError(
            f"No baseline login context available for {account_id}"
        )

    context_row = baseline_logins.iloc[
        int(rng.integers(0, len(baseline_logins)))
    ]

    device_id = str(context_row["device_id"])
    channel = context_row["channel"]
    location_id = context_row["location_id"]
    selected_ip = context_row["ip_address"]
    network_type = context_row["network_type"]
    asn_id = context_row["asn_id"]
    latitude = context_row["latitude"]
    longitude = context_row["longitude"]

    common_context = {
        "account_id": account_id,
        "session_id": f"SES_{next_session_id:06d}",
        "device_id": device_id,
        "channel": channel,
        "location_id": location_id,
        "ip_address": selected_ip,
        "network_type": network_type,
        "asn_id": asn_id,
        "latitude": latitude,
        "longitude": longitude
    }

    next_session_id += 1

    # D. Select a historically plausible transfer amount
    baseline_transfers = account_tx[
        account_tx["transaction_type"] == "transfer"
    ]

    if baseline_transfers.empty:
        raise ValueError(
            f"No baseline transfers available for {account_id}"
        )

    amount = float(
        rng.choice(baseline_transfers["amount"].to_numpy())
    )

    # E. Generate episode timestamps
    injection_date = (
        observation_start + pd.Timedelta(days=injection_day - 1)
    )

    session_start = (
        injection_date
        + pd.Timedelta(hours=int(rng.integers(6, 21)))
        + pd.Timedelta(minutes=int(rng.integers(0, 60)))
    )

    login_time = session_start
    beneficiary_time = session_start + pd.Timedelta(minutes=5)
    transfer_time = session_start + pd.Timedelta(minutes=15)

    # F. Login
    s2_activities.append({
        "event_id": f"EVT_{next_event_id:07d}",
        **common_context,
        "timestamp": login_time,
        "activity_type": "login",
        "outcome": "success",
        "target_id": None
    })
    next_event_id += 1

    # G. Add a previously unseen beneficiary
    s2_activities.append({
        "event_id": f"EVT_{next_event_id:07d}",
        **common_context,
        "timestamp": beneficiary_time,
        "activity_type": "beneficiary_add",
        "outcome": "success",
        "target_id": counterparty_id
    })
    next_event_id += 1

    # H. Transfer to the newly added beneficiary
    s2_transactions.append({
        "transaction_id": f"TXN_{next_transaction_id:06d}",
        **common_context,
        "timestamp": transfer_time,
        "amount": amount,
        "counterparty_id": counterparty_id,
        "transaction_type": "transfer"
    })
    next_transaction_id += 1


# ==================================================
# 14. VALIDATE AND EXPORT S2 PREVIEW
# ==================================================

s2_transactions_df = pd.DataFrame(s2_transactions)
s2_activities_df = pd.DataFrame(s2_activities)

assert len(s2_transactions_df) == 5
assert len(s2_activities_df) == 10

assert s2_transactions_df["account_id"].nunique() == 5
assert s2_activities_df["account_id"].nunique() == 5

assert s2_transactions_df["session_id"].nunique() == 5
assert s2_activities_df["session_id"].nunique() == 5

assert set(s2_transactions_df["session_id"]) == set(
    s2_activities_df["session_id"]
)

assert s2_activities_df["activity_type"].value_counts().to_dict() == {
    "login": 5,
    "beneficiary_add": 5
}

assert s2_activities_df.loc[
    s2_activities_df["activity_type"] == "beneficiary_add",
    "target_id"
].notna().all()

# Each transfer must go to the beneficiary added in the same episode.
for account_id in s2_plan["account_id"]:

    added_beneficiary = s2_activities_df.loc[
        (s2_activities_df["account_id"] == account_id)
        & (s2_activities_df["activity_type"] == "beneficiary_add"),
        "target_id"
    ].iloc[0]

    transfer_beneficiary = s2_transactions_df.loc[
        s2_transactions_df["account_id"] == account_id,
        "counterparty_id"
    ].iloc[0]

    assert added_beneficiary == transfer_beneficiary

    # Verify that the beneficiary was new to this account.
    existing_counterparties = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "counterparty_id"
        ].dropna()
    ) | set(
        activities.loc[
            (activities["account_id"] == account_id)
            & (activities["target_id"].notna()),
            "target_id"
        ]
    )

    assert added_beneficiary not in existing_counterparties

# Validate familiar device and IP context.
for account_id in s2_plan["account_id"]:

    injected_events = s2_activities_df[
        s2_activities_df["account_id"] == account_id
    ]

    injected_device = injected_events["device_id"].iloc[0]
    injected_ip = injected_events["ip_address"].iloc[0]

    existing_account_devices = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "device_id"
        ]
    ) | set(
        activities.loc[
            activities["account_id"] == account_id,
            "device_id"
        ]
    )

    existing_account_ips = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "ip_address"
        ]
    ) | set(
        activities.loc[
            activities["account_id"] == account_id,
            "ip_address"
        ]
    )

    assert injected_device in existing_account_devices
    assert injected_ip in existing_account_ips

# Verify registry references.
assert s2_transactions_df["counterparty_id"].isin(
    counterparty_ids
).all()

assert s2_activities_df["target_id"].dropna().isin(
    counterparty_ids
).all()

# Export S2 previews.
s2_transactions_df.to_csv(
    RESULTS_DIR / "s2_injected_transactions_preview.csv",
    index=False
)

s2_activities_df.to_csv(
    RESULTS_DIR / "s2_injected_activities_preview.csv",
    index=False
)

print("\nS2 — BENEFICIARY MANIPULATION")
print("Accounts:", s2_plan["account_id"].nunique())
print("New sessions:", s2_transactions_df["session_id"].nunique())
print("Injected transactions:", len(s2_transactions_df))
print("Injected account activities:", len(s2_activities_df))
print("New beneficiary associations:", len(used_s2_counterparties))
print("S2 injection preview exported successfully.")



# ==================================================
# 15. SCENARIO S3 — TRANSACTION BURST
# ==================================================

s3_plan = scenario_plan[
    scenario_plan["scenario_id"] == "S3"
].copy()

s3_transactions = []
s3_activities = []

BURST_WINDOW_MINUTES = 10

# Calculate each account's historical maximum transaction
# frequency in a rolling 10-minute window.
baseline_frequency = {}

for account_id, group in baseline_transactions.groupby("account_id"):

    group = group.sort_values("timestamp")

    rolling_counts = (
        group
        .set_index("timestamp")["transaction_id"]
        .rolling("10min")
        .count()
    )

    baseline_frequency[account_id] = int(rolling_counts.max())

# Continue identifiers after baseline, S1 and S2.
next_transaction_id = max(
    transactions["transaction_id"].str.extract(r"(\d+)$")[0].astype(int).max(),
    s1_transactions_df["transaction_id"].str.extract(r"(\d+)$")[0].astype(int).max(),
    s2_transactions_df["transaction_id"].str.extract(r"(\d+)$")[0].astype(int).max()
) + 1

next_event_id = max(
    activities["event_id"].str.extract(r"(\d+)$")[0].astype(int).max(),
    s1_activities_df["event_id"].str.extract(r"(\d+)$")[0].astype(int).max(),
    s2_activities_df["event_id"].str.extract(r"(\d+)$")[0].astype(int).max()
) + 1

next_session_id = max(
    all_session_ids.str.extract(r"(\d+)$")[0].astype(int).max(),
    s1_transactions_df["session_id"].str.extract(r"(\d+)$")[0].astype(int).max(),
    s2_transactions_df["session_id"].str.extract(r"(\d+)$")[0].astype(int).max()
) + 1


for _, scenario in s3_plan.iterrows():

    account_id = scenario["account_id"]
    injection_day = int(scenario["injection_day"])

    # A. Retrieve account baseline history.
    account_tx = baseline_transactions[
        baseline_transactions["account_id"] == account_id
    ].copy()

    account_act = baseline_activities[
        baseline_activities["account_id"] == account_id
    ].copy()

    if len(account_tx) < MINIMUM_BASELINE_TRANSACTIONS:
        raise ValueError(
            f"Insufficient baseline transactions for {account_id}"
        )

    # B. Determine account-relative burst size.
    historical_max = baseline_frequency[account_id]
    burst_size = historical_max + 1

    if len(account_tx) < burst_size:
        raise ValueError(
            f"Insufficient historical transactions to sample "
            f"{burst_size} records for {account_id}"
        )

    # Sample distinct historical transactions.
    selected_indices = rng.choice(
        account_tx.index.to_numpy(),
        size=burst_size,
        replace=False
    )

    selected_transactions = account_tx.loc[
        selected_indices
    ].copy()

    # C. Select a familiar baseline login context.
    baseline_logins = account_act[
        account_act["activity_type"] == "login"
    ].copy()

    if baseline_logins.empty:
        raise ValueError(
            f"No baseline login context available for {account_id}"
        )

    context_row = baseline_logins.iloc[
        int(rng.integers(0, len(baseline_logins)))
    ]

    device_id = str(context_row["device_id"])
    channel = context_row["channel"]
    location_id = context_row["location_id"]
    selected_ip = context_row["ip_address"]
    network_type = context_row["network_type"]
    asn_id = context_row["asn_id"]
    latitude = context_row["latitude"]
    longitude = context_row["longitude"]

    # D. Create a new session.
    session_id = f"SES_{next_session_id:06d}"
    next_session_id += 1

    # E. Generate episode timestamps.
    injection_date = (
        observation_start + pd.Timedelta(days=injection_day - 1)
    )

    session_start = (
        injection_date
        + pd.Timedelta(hours=int(rng.integers(6, 21)))
        + pd.Timedelta(minutes=int(rng.integers(0, 60)))
    )

    common_context = {
        "account_id": account_id,
        "session_id": session_id,
        "device_id": device_id,
        "channel": channel,
        "location_id": location_id,
        "ip_address": selected_ip,
        "network_type": network_type,
        "asn_id": asn_id,
        "latitude": latitude,
        "longitude": longitude
    }

    # F. Generate login event.
    s3_activities.append({
        "event_id": f"EVT_{next_event_id:07d}",
        **common_context,
        "timestamp": session_start,
        "activity_type": "login",
        "outcome": "success",
        "target_id": None
    })
    next_event_id += 1

    # G. Distribute transactions across a 10-minute window.
    # The interval adapts to the number of transactions.
    transaction_interval_minutes = (
        BURST_WINDOW_MINUTES / burst_size
    )

    for transaction_index, (_, historical_tx) in enumerate(
        selected_transactions.iterrows(),
        start=1
    ):

        transaction_time = (
            session_start
            + pd.Timedelta(
                minutes=transaction_index * transaction_interval_minutes
            )
        )

        s3_transactions.append({
            "transaction_id": f"TXN_{next_transaction_id:06d}",
            **common_context,
            "timestamp": transaction_time,
            "amount": float(historical_tx["amount"]),
            "counterparty_id": str(historical_tx["counterparty_id"]),
            "transaction_type": str(historical_tx["transaction_type"])
        })

        next_transaction_id += 1


# ==================================================
# 16. VALIDATE AND EXPORT S3 PREVIEW
# ==================================================

s3_transactions_df = pd.DataFrame(s3_transactions)
s3_activities_df = pd.DataFrame(s3_activities)

expected_burst_sizes = {
    account_id: baseline_frequency[account_id] + 1
    for account_id in s3_plan["account_id"]
}

expected_total_transactions = sum(expected_burst_sizes.values())

assert len(s3_transactions_df) == expected_total_transactions
assert len(s3_activities_df) == 5

assert s3_transactions_df["account_id"].nunique() == 5
assert s3_activities_df["account_id"].nunique() == 5

assert s3_transactions_df["session_id"].nunique() == 5
assert s3_activities_df["session_id"].nunique() == 5

assert set(s3_transactions_df["session_id"]) == set(
    s3_activities_df["session_id"]
)

assert s3_activities_df["activity_type"].value_counts().to_dict() == {
    "login": 5
}

# Each account must exceed its historical 10-minute maximum.
for account_id in s3_plan["account_id"]:

    account_transactions = s3_transactions_df[
        s3_transactions_df["account_id"] == account_id
    ].sort_values("timestamp")

    account_login = s3_activities_df.loc[
        s3_activities_df["account_id"] == account_id,
        "timestamp"
    ].iloc[0]

    expected_count = expected_burst_sizes[account_id]

    assert len(account_transactions) == expected_count

    # Verify that all transactions occur after login
    # and fit within the same 10-minute window.
    time_offsets = (
        account_transactions["timestamp"] - account_login
    ).dt.total_seconds() / 60

    assert time_offsets.min() > 0
    assert time_offsets.max() <= BURST_WINDOW_MINUTES

    assert (
        account_transactions["timestamp"].max()
        - account_transactions["timestamp"].min()
    ) < pd.Timedelta(minutes=BURST_WINDOW_MINUTES)

    # Verify that injected transaction characteristics
    # belong to this account's baseline history.
    historical_transactions = baseline_transactions[
        baseline_transactions["account_id"] == account_id
    ]

    historical_signatures = set(
        zip(
            historical_transactions["transaction_type"],
            historical_transactions["amount"],
            historical_transactions["counterparty_id"]
        )
    )

    injected_signatures = set(
        zip(
            account_transactions["transaction_type"],
            account_transactions["amount"],
            account_transactions["counterparty_id"]
        )
    )

    assert injected_signatures.issubset(historical_signatures)

    # Verify familiar device and IP context.
    injected_login = s3_activities_df[
        s3_activities_df["account_id"] == account_id
    ].iloc[0]

    existing_account_devices = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "device_id"
        ]
    ) | set(
        activities.loc[
            activities["account_id"] == account_id,
            "device_id"
        ]
    )

    existing_account_ips = set(
        transactions.loc[
            transactions["account_id"] == account_id,
            "ip_address"
        ]
    ) | set(
        activities.loc[
            activities["account_id"] == account_id,
            "ip_address"
        ]
    )

    assert injected_login["device_id"] in existing_account_devices
    assert injected_login["ip_address"] in existing_account_ips

    # Verify counterparty references.
    assert account_transactions["counterparty_id"].isin(
        counterparty_ids
    ).all()

    # Verify the injected burst exceeds the historical maximum.
    assert len(account_transactions) > baseline_frequency[account_id]


# Export S3 previews.
s3_transactions_df.to_csv(
    RESULTS_DIR / "s3_injected_transactions_preview.csv",
    index=False
)

s3_activities_df.to_csv(
    RESULTS_DIR / "s3_injected_activities_preview.csv",
    index=False
)

print("\nS3 — TRANSACTION BURST")
print("Accounts:", s3_plan["account_id"].nunique())
print("New sessions:", s3_transactions_df["session_id"].nunique())
print("Injected transactions:", len(s3_transactions_df))
print("Injected account activities:", len(s3_activities_df))
print("\nAccount-relative burst sizes:")

for account_id, burst_size in expected_burst_sizes.items():
    print(
        f"{account_id}: baseline maximum = "
        f"{baseline_frequency[account_id]}, "
        f"injected burst = {burst_size}"
    )

print("\nS3 injection preview exported successfully.")


print("\nINITIAL DATA INSPECTION COMPLETED")
