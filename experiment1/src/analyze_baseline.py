from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

transactions = pd.read_csv(DATA_DIR / "transactions_base.csv")
activities = pd.read_csv(DATA_DIR / "account_activity_base.csv")
accounts = pd.read_csv(DATA_DIR / "accounts.csv")

transactions["timestamp"] = pd.to_datetime(transactions["timestamp"])
activities["timestamp"] = pd.to_datetime(activities["timestamp"])


# --------------------------------------------------
# 3. Transaction volume per account
# --------------------------------------------------

tx_per_account = (
    transactions.groupby("account_id")
    .size()
    .rename("transaction_count")
    .reset_index()
)

tx_per_account.to_csv(
    TABLES_DIR / "transactions_per_account.csv",
    index=False
)

print("\nTRANSACTION VOLUME PER ACCOUNT")
print("=============================")
print(tx_per_account["transaction_count"].describe().round(2))


# --------------------------------------------------
# 4. Transaction amount analysis
# --------------------------------------------------

amount_summary = transactions["amount"].describe().round(2)

amount_summary.to_csv(
    TABLES_DIR / "transaction_amount_summary.csv"
)

print("\nTRANSACTION AMOUNT SUMMARY")
print("=========================")
print(amount_summary)


# --------------------------------------------------
# 5. Transaction type distribution
# --------------------------------------------------

transaction_type_counts = (
    transactions["transaction_type"]
    .value_counts()
    .rename_axis("transaction_type")
    .reset_index(name="count")
)

transaction_type_counts.to_csv(
    TABLES_DIR / "transaction_type_distribution.csv",
    index=False
)

print("\nTRANSACTION TYPES")
print("================")
print(transaction_type_counts)


# --------------------------------------------------
# 6. Account activity distribution
# --------------------------------------------------

activity_counts = (
    activities["activity_type"]
    .value_counts()
    .rename_axis("activity_type")
    .reset_index(name="count")
)

activity_counts.to_csv(
    TABLES_DIR / "activity_type_distribution.csv",
    index=False
)

print("\nACCOUNT ACTIVITY TYPES")
print("=====================")
print(activity_counts)


# --------------------------------------------------
# 7. Activity volume per account
# --------------------------------------------------

activities_per_account = (
    activities.groupby("account_id")
    .size()
    .rename("activity_count")
    .reset_index()
)

activities_per_account.to_csv(
    TABLES_DIR / "activities_per_account.csv",
    index=False
)

print("\nACTIVITY VOLUME PER ACCOUNT")
print("===========================")
print(
    activities_per_account["activity_count"]
    .describe()
    .round(2)
)


# --------------------------------------------------
# 8. Counterparty distribution
# --------------------------------------------------

counterparty_counts = (
    transactions["counterparty_id"]
    .value_counts()
    .rename_axis("counterparty_id")
    .reset_index(name="transaction_count")
)

counterparty_counts.to_csv(
    TABLES_DIR / "counterparty_distribution.csv",
    index=False
)

print("\nTOP 10 COUNTERPARTIES")
print("=====================")
print(counterparty_counts.head(10))


# --------------------------------------------------
# 9. Daily transaction volume
# --------------------------------------------------

transactions["date"] = transactions["timestamp"].dt.date

daily_tx_counts = (
    transactions.groupby("date")
    .size()
    .rename("transaction_count")
    .reset_index()
)

daily_tx_counts.to_csv(
    TABLES_DIR / "daily_transaction_counts.csv",
    index=False
)


# --------------------------------------------------
# 10. Visualization: transaction volume per account
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.hist(
    tx_per_account["transaction_count"],
    bins=10
)

plt.title("Transaction Volume per Account")
plt.xlabel("Transactions per Account")
plt.ylabel("Number of Accounts")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "transactions_per_account.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. Visualization: transaction amounts
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.hist(
    transactions["amount"],
    bins=30
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "transaction_amount_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 12. Visualization: daily transaction volume
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    daily_tx_counts["date"].astype(str),
    daily_tx_counts["transaction_count"],
    marker="o"
)

plt.title("Daily Transaction Volume")
plt.xlabel("Date")
plt.ylabel("Number of Transactions")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "daily_transaction_volume.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. Visualization: activity types
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.bar(
    activity_counts["activity_type"],
    activity_counts["count"]
)

plt.title("Account Activity Type Distribution")
plt.xlabel("Activity Type")
plt.ylabel("Frequency")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "activity_type_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. Completion report
# --------------------------------------------------

print("\nBASELINE ANALYSIS COMPLETED")
print("===========================")

print(f"Transactions analyzed: {len(transactions)}")
print(f"Accounts analyzed: {len(accounts)}")
print(f"Activities analyzed: {len(activities)}")

print(f"\nTables saved to: {TABLES_DIR}")
print(f"Figures saved to: {FIGURES_DIR}")