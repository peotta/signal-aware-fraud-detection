
import json
import ipaddress
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. LOAD CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "experiment_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

SEED = config["random_seed"]
rng = np.random.default_rng(SEED)

N_ACCOUNTS = config["n_accounts"]
N_DAYS = config["n_days"]
N_COUNTERPARTIES = config["n_counterparties"]
N_DEVICES = config["n_devices"]
N_LOCATIONS = config["n_locations"]
DAILY_ENGAGEMENT_PROBABILITY = config["daily_engagement_probability"]
CHANNELS = config["channels"]
ACTIVITY_TYPES = config["account_activity_types"]
NETWORK_TYPES = config["network_types"]

START_DATE = pd.Timestamp("2026-01-01")


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def random_choice(values):
    """Return a Python string selected by the random generator."""
    return str(rng.choice(values))


def generate_ip_addresses(network_ranges, count):
    """Generate unique synthetic IPs from documentation-only ranges."""

    available_ips = []

    for range_string in network_ranges:
        network = ipaddress.ip_network(range_string)

        for address in network.hosts():
            available_ips.append(str(address))

    if count > len(available_ips):
        raise ValueError("Not enough IP addresses in configured ranges.")

    selected_indices = rng.choice(
        len(available_ips),
        size=count,
        replace=False
    )

    return [available_ips[int(i)] for i in selected_indices]


# ==================================================
# 3. DEFINE FICTIONAL ENTITIES
# ==================================================

account_ids = [
    f"ACC_{i:03d}" for i in range(1, N_ACCOUNTS + 1)
]

counterparty_ids = [
    f"CP_{i:03d}" for i in range(1, N_COUNTERPARTIES + 1)
]

device_ids = [
    f"DEV_{i:03d}" for i in range(1, N_DEVICES + 1)
]

location_ids = [
    f"LOC_{i:02d}" for i in range(1, N_LOCATIONS + 1)
]

transaction_types = [
    "payment",
    "transfer",
    "purchase"
]

# The configuration maps each location to [latitude, longitude].
location_coordinates = config["location_coordinates"]

for location_id in location_ids:
    if location_id not in location_coordinates:
        raise ValueError(
            f"Missing coordinates for {location_id} in configuration."
        )


# ==================================================
# 4. GENERATE SYNTHETIC NETWORK REGISTRY
# ==================================================

network_ids = [
    f"NET_{i:03d}"
    for i in range(1, config["n_networks"] + 1)
]

asn_ids = [
    f"ASN_{i:03d}"
    for i in range(1, config["n_asns"] + 1)
]

ip_addresses = generate_ip_addresses(
    config["synthetic_ip_ranges"],
    len(network_ids)
)

network_registry = []

for i, network_id in enumerate(network_ids):

    network_registry.append({
        "network_id": network_id,
        "ip_address": ip_addresses[i],
        "network_type": random_choice(NETWORK_TYPES),
        "asn_id": random_choice(asn_ids)
    })

network_registry_df = pd.DataFrame(network_registry)


# ==================================================
# 5. GENERATE ACCOUNT PROFILES
# ==================================================

accounts = []
account_profiles = {}

for account_id in account_ids:

    preferred_channel = random_choice(CHANNELS)
    home_location = random_choice(location_ids)
    preferred_network = random_choice(network_ids)

    preferred_counterparties = rng.choice(
        counterparty_ids,
        size=int(rng.integers(5, 10)),
        replace=False
    ).tolist()

    preferred_devices = rng.choice(
        device_ids,
        size=int(rng.integers(1, 4)),
        replace=False
    ).tolist()

    daily_transaction_rate = int(rng.integers(2, 7))
    amount_scale = float(rng.uniform(0.7, 1.5))

    account_profiles[account_id] = {
        "preferred_channel": preferred_channel,
        "home_location": home_location,
        "preferred_network": preferred_network,
        "preferred_counterparties": preferred_counterparties,
        "preferred_devices": preferred_devices,
        "daily_transaction_rate": daily_transaction_rate,
        "amount_scale": amount_scale
    }

    accounts.append({
        "account_id": account_id,
        "account_segment": (
            "high_activity"
            if daily_transaction_rate >= 5
            else "standard"
        ),
        "preferred_channel": preferred_channel,
        "home_location_id": home_location,
        "preferred_network_id": preferred_network,
        "account_start_date": (
            START_DATE - pd.Timedelta(
                days=int(rng.integers(30, 366))
            )
        ).date()
    })

accounts_df = pd.DataFrame(accounts)


# ==================================================
# 6. GENERATE SHARED SESSIONS AND EVENTS
# ==================================================

transactions = []
account_activities = []

session_counter = 0
transaction_counter = 0
activity_counter = 0

activity_weights = {
    "failed_login": 0.08,
    "balance_inquiry": 0.30,
    "limit_inquiry": 0.15,
    "beneficiary_view": 0.15,
    "beneficiary_add": 0.04,
    "statement_view": 0.20,
    "device_registration": 0.03
}

activity_choices = list(activity_weights.keys())

activity_probabilities = np.array(
    list(activity_weights.values()),
    dtype=float
)

activity_probabilities /= activity_probabilities.sum()

for account_id in account_ids:

    profile = account_profiles[account_id]

    for day in range(N_DAYS):

        #Deterimne whether the account is active on this day.
        if rng.random() >= DAILY_ENGAGEMENT_PROBABILITY:
            continue
        
        # Number of sessions for this account on this day.
        session_count = int(
            rng.integers(
                config["sessions_per_account_day_min"],
                config["sessions_per_account_day_max"] + 1
            )
        )

        # Daily transaction volume varies by account.
        daily_transaction_count = int(
            rng.poisson(profile["daily_transaction_rate"])
        )

        # Assign transactions to sessions.
        transaction_session_indices = rng.integers(
            0,
            session_count,
            size=daily_transaction_count
        )

        for session_index in range(session_count):

            session_counter += 1
            session_id = f"SES_{session_counter:06d}"

            # Sessions occur between 06:00 and 21:00.
            seconds_after_midnight = int(
                rng.integers(6 * 3600, 21 * 3600)
            )

            session_start = (
                START_DATE
                + pd.Timedelta(days=day)
                + pd.Timedelta(seconds=seconds_after_midnight)
            )

            # Shared device and channel context within session.
            if rng.random() < 0.88:
                device_id = random_choice(
                    profile["preferred_devices"]
                )
            else:
                device_id = random_choice(device_ids)

            if rng.random() < 0.82:
                channel = profile["preferred_channel"]
            else:
                channel = random_choice(CHANNELS)

            if rng.random() < 0.85:
                location_id = profile["home_location"]
            else:
                location_id = random_choice(location_ids)

            # Shared network context within session.
            if rng.random() < 0.85:
                network_id = profile["preferred_network"]
            else:
                network_id = random_choice(network_ids)

            network_record = network_registry_df.loc[
                network_registry_df["network_id"] == network_id
            ].iloc[0]

            ip_address = network_record["ip_address"]
            network_type = network_record["network_type"]
            asn_id = network_record["asn_id"]

            latitude, longitude = location_coordinates[location_id]

            context = {
                "account_id": account_id,
                "session_id": session_id,
                "device_id": device_id,
                "channel": channel,
                "location_id": location_id,
                "ip_address": ip_address,
                "network_type": network_type,
                "asn_id": asn_id,
                "latitude": latitude,
                "longitude": longitude
            }

            # ------------------------------------------
            # 6A. NON-TRANSACTIONAL ACCOUNT ACTIVITIES
            # ------------------------------------------

            # Every session starts with a successful login.
            activity_events = [
                ("login", "success", None)
            ]

            # Each session contains 1-4 additional activities.
            additional_count = int(rng.integers(1, 5))

            selected_activities = rng.choice(
                activity_choices,
                size=additional_count,
                replace=True,
                p=activity_probabilities
            )

            for activity_type in selected_activities:

                target_id = None
                outcome = "success"

                if activity_type == "failed_login":
                    outcome = "failed"

                elif activity_type in [
                    "beneficiary_view",
                    "beneficiary_add"
                ]:
                    target_id = random_choice(counterparty_ids)

                activity_events.append(
                    (str(activity_type), outcome, target_id)
                )

            assigned_transactions = int(
               np.sum(transaction_session_indices == session_index)
            )

            additional_activity_count = len(activity_events) - 1

            total_event_count = (
                additional_activity_count + assigned_transactions
            )

            event_offsets = rng.choice(
                    np.arange(1, 2701),
                    size=total_event_count,
                    replace=False
                )

            activity_offsets = np.sort(event_offsets[:additional_activity_count])

            transaction_offsets = np.sort(event_offsets[additional_activity_count:])


            for event_index, (
                activity_type,
                outcome,
                target_id
            ) in enumerate(activity_events):

                activity_counter += 1

                if activity_type == "login":
                    event_timestamp = session_start
                else:
                    event_timestamp = (
                        session_start
                        + pd.Timedelta(
                            seconds=int(activity_offsets[event_index - 1])
                        )
                    )

                account_activities.append({
                    "event_id": f"EVT_{activity_counter:07d}",
                    **context,
                    "timestamp": event_timestamp,
                    "activity_type": activity_type,
                    "outcome": outcome,
                    "target_id": target_id
                })

            # ------------------------------------------
            # 6B. FINANCIAL TRANSACTIONS
            # ------------------------------------------

           
            for _ in range(assigned_transactions):

                transaction_counter += 1

                transaction_timestamp = (
                    session_start
                    + pd.Timedelta(
                        seconds=int(transaction_offsets[_])
                    )
                )

                amount = float(
                    np.clip(
                        rng.lognormal(
                            mean=np.log(
                                120 * profile["amount_scale"]
                            ),
                            sigma=0.75
                        ),
                        5,
                        5000
                    )
                )

                if rng.random() < 0.82:
                    counterparty_id = random_choice(
                        profile["preferred_counterparties"]
                    )
                else:
                    counterparty_id = random_choice(
                        counterparty_ids
                    )

                transaction_type = random_choice(
                    transaction_types
                )

                transactions.append({
                    "transaction_id": (
                        f"TXN_{transaction_counter:06d}"
                    ),
                    **context,
                    "timestamp": transaction_timestamp,
                    "amount": round(amount, 2),
                    "counterparty_id": counterparty_id,
                    "transaction_type": transaction_type
                })


# ==================================================
# 7. BUILD DATAFRAMES
# ==================================================

transactions_df = pd.DataFrame(transactions)

account_activities_df = pd.DataFrame(account_activities)

transactions_df = (
    transactions_df
    .sort_values(["timestamp", "account_id"])
    .reset_index(drop=True)
)

account_activities_df = (
    account_activities_df
    .sort_values(["timestamp", "account_id"])
    .reset_index(drop=True)
)

transactions_df["transaction_id"] = [
    f"TXN_{i:06d}"
    for i in range(1, len(transactions_df) + 1)
]

account_activities_df["event_id"] = [
    f"EVT_{i:07d}"
    for i in range(1, len(account_activities_df) + 1)
]


# ==================================================
# 8. VALIDATE DATA CONSISTENCY
# ==================================================

assert len(accounts_df) == N_ACCOUNTS

assert transactions_df["transaction_id"].is_unique
assert account_activities_df["event_id"].is_unique
assert transactions_df["session_id"].notna().all()
assert account_activities_df["session_id"].notna().all()

assert set(transactions_df["account_id"]).issubset(
    set(accounts_df["account_id"])
)

assert set(account_activities_df["account_id"]).issubset(
    set(accounts_df["account_id"])
)

assert set(transactions_df["session_id"]).issubset(
    set(account_activities_df["session_id"])
)

assert set(account_activities_df["ip_address"]).issubset(
    set(network_registry_df["ip_address"])
)

assert set(transactions_df["ip_address"]).issubset(
    set(network_registry_df["ip_address"])
)

assert set(account_activities_df["activity_type"]).issubset(
    set(ACTIVITY_TYPES)
)

# Each session must have one consistent shared context.
session_context_fields = [
    "account_id",
    "device_id",
    "channel",
    "location_id",
    "ip_address",
    "network_type",
    "asn_id"
]

combined_events = pd.concat(
    [
        transactions_df[
            ["session_id"] + session_context_fields
        ],
        account_activities_df[
            ["session_id"] + session_context_fields
        ]
    ],
    ignore_index=True
)

assert combined_events[
    session_context_fields
].notna().all().all(), "Missing session context values."

for field in session_context_fields:
    assert (
        combined_events
        .groupby("session_id")[field]
        .nunique(dropna=False)
        .max() == 1
    ), f"Inconsistent {field} within a session."


# ==================================================
# 9. EXPORT DATASETS
# ==================================================

OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

accounts_df.to_csv(
    OUTPUT_DIR / "accounts.csv",
    index=False
)

transactions_df.to_csv(
    OUTPUT_DIR / "transactions_base.csv",
    index=False
)

account_activities_df.to_csv(
    OUTPUT_DIR / "account_activity_base.csv",
    index=False
)

network_registry_df.to_csv(
    OUTPUT_DIR / "network_registry.csv",
    index=False
)


# ==================================================
# 10. GENERATION REPORT
# ==================================================

print("\nSYNTHETIC DATA GENERATION COMPLETED")
print("===================================")

print(f"Generator version: {config['generator_version']}")
print(f"Random seed: {SEED}")

print(f"\nAccounts: {len(accounts_df)}")
print(f"Transactions: {len(transactions_df)}")
print(f"Account activities: {len(account_activities_df)}")
print(f"Sessions: "f"{account_activities_df['session_id'].nunique()}")
print(f"Unique transaction accounts: "f"{transactions_df['account_id'].nunique()}")

print(f"\nCounterparties available: {N_COUNTERPARTIES}")
print(f"Devices available: {N_DEVICES}")
print(f"Channels: {len(CHANNELS)}")
print(f"Locations: {N_LOCATIONS}")
print(f"Networks: {len(network_registry_df)}")
print(f"ASNs: {len(asn_ids)}")

print("\nActivity type counts:")
print(
    account_activities_df["activity_type"]
    .value_counts()
    .sort_index()
)

print("\nTransaction observation period:")
print(transactions_df["timestamp"].min())
print(transactions_df["timestamp"].max())

print("\nAccount activity observation period:")
print(account_activities_df["timestamp"].min())
print(account_activities_df["timestamp"].max())

print("\nAverage transactions per account:")
print(round(len(transactions_df) / N_ACCOUNTS, 2))

print("\nSession consistency checks: PASSED")

if not (
    config["target_transactions_min"]
    <= len(transactions_df)
    <= config["target_transactions_max"]
):
    print("\nWARNING: Transaction count outside configured target range.")

print("\nOutput files:")
for filename in [
    "accounts.csv",
    "transactions_base.csv",
    "account_activity_base.csv",
    "network_registry.csv"
]:
    print(f"- {OUTPUT_DIR / filename}")

print("\nTransaction preview:")
print(transactions_df.head(5).to_string(index=False))

print("\nAccount activity preview:")
print(account_activities_df.head(5).to_string(index=False))
