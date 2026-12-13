# Synthetic Dataset Data Dictionary

## 1. Overview

This dataset is a controlled synthetic environment designed to demonstrate the operationalization and analysis of signal families in financial fraud detection. It contains fictional account-level, transactional, account-activity, and network-origin data.

The dataset represents 100 fictional accounts observed over 30 days, with transactions and non-monetary activities organized into sessions. The environment includes artificial identifiers, locations, network origins, and contextual attributes.

No real customer data, real IP addresses or real geolocation data are used.

## 2. Dataset components

| Dataset | Description |
|---|---|
| `accounts.csv` | Account-level attributes and behavioral context |
| `transactions_base.csv` | Baseline financial transactions generated during the observation period |
| `account_activity_base.csv` | Baseline non-monetary account activities |
| `network_registry.csv` | Synthetic network-origin registry |
| `transactions_synthetic_scenarios.csv` | Baseline transactions combined with controlled scenario injections |
| `account_activity_synthetic_scenarios.csv` | Baseline account activities combined with controlled scenario injections |
| `scenario_ground_truth.csv` | Episode-level metadata identifying injected scenarios, affected accounts, and injected event counts |
| `session_features.csv` | Session-level feature table derived from the assembled transaction and account-activity streams |

## 3. Transactions

One row represents one financial transaction event, recording a movement of funds.

| Field | Description |
|---|---|
| `transaction_id` | Unique transaction identifier |
| `account_id` | Originating account |
| `session_id` | Session associated with the transaction |
| `device_id` | Device associated with the session |
| `channel` | Transaction channel |
| `location_id` | Artificial location identifier |
| `ip_address` | Synthetic network-origin IP address |
| `network_type` | Network classification |
| `asn_id` | Artificial autonomous system identifier |
| `latitude` | Artificial latitude associated with the location |
| `longitude` | Artificial longitude associated with the location |
| `timestamp` | Transaction timestamp |
| `amount` | Transaction amount in synthetic currency units, rounded to two decimal places |
| `counterparty_id` | Identifier of the synthetic counterparty associated with the transaction |
| `transaction_type` | Transaction category. Generated categories are payment, transfer and purchase |

## 4. Account activities

One row represents one non-monetary account event, such as a login, balance inquiry, statement view, or beneficiary consultation.

| Field | Description |
|---|---|
| `event_id` | Unique activity identifier |
| `account_id` | Account associated with the activity |
| `session_id` | Session associated with the activity |
| `device_id` | Device associated with the session |
| `channel` | Activity channel |
| `location_id` | Artificial location identifier |
| `ip_address` | Synthetic network-origin IP address |
| `network_type` | Network classification |
| `asn_id` | Artificial autonomous system identifier |
| `latitude` | Artificial latitude associated with the location |
| `longitude` | Artificial longitude associated with the location |
| `timestamp` | Activity timestamp |
| `activity_type` | Activity category |
| `outcome` | Activity outcome |
| `target_id` | Optional counterparty identifier associated with beneficiary-related activities. Populated only for `beneficiary_view` and `beneficiary_add`; null for all other activity types. |

The activity stream includes login, failed login, balance inquiry, limit inquiry, beneficiary view, beneficiary addition, statement view, and device registration events.

`target_id` is optional and is populated only for `beneficiary_view` and `beneficiary_add` activities. In both cases, it references an identifier from the synthetic counterparty population. It is null for all other activity types.

## 5. Accounts

One row represents one fictional account.

| Field | Description |
|---|---|
| `account_id` | Unique identifier assigned to a fictional account |
| `account_segment` | Synthetic account classification derived from the generated daily transaction rate. Values are standard and high_activity |
| `preferred_channel` | Synthetic preferred channel assigned to the account during data generation. It is used as the session channel in approximately 82% of channel selections |
| `home_location_id` | Artificial location identifier assigned as the account's home-location reference. It does not represent a real customer address |
| `preferred_network_id` | Identifier of the synthetic network assigned as the account's preferred network reference |
| `account_start_date` | Artificial account creation date, generated between 30 and 365 days before the observation period begins |

## 6. Network registry

One row represents one synthetic network entry.

| Field | Description |
|---|---|
| `network_id` | Unique network identifier |
| `ip_address` | Synthetic IP address |
| `network_type` | Network classification |
| `asn_id` | Artificial ASN identifier |

IP addresses are drawn from IPv4 address ranges reserved for documentation purposes. Network, ASN, and IP associations are artificially generated and do not represent real-world network infrastructure, network ownership or geolocation.

## 7. Session model

Sessions provide a shared context across transactional and non-monetary activities. Events within a session share the same account, device, channel, location, IP address, network type, and ASN.

Each session contains exactly one login event. Other activities and transactions occur at or after the session login timestamp.

## 8. Observation Period and Data Generation

The synthetic environment covers a 30-day observation period, from January 1 to January 30, 2026. The first 20 days constitute the baseline reference period, while the remaining 10 days are used for controlled scenario injection. Baseline data generation continues throughout the observation period, providing ordinary background activity during the injection window.

The baseline dataset was generated using random seed 42 and generator version 0.3.0. Its main characteristics are summarized below.

| Parameter | Value |
|---|---:|
| Observation period | 30 days |
| Baseline reference period | Days 1–20 |
| Scenario injection period | Days 21–30 |
| Number of accounts | 100 |
| Baseline transactions | 10,382 |
| Baseline non-monetary account activities | 18,244 |
| Baseline sessions | 5,237 |
| Random seed | 42 |
| Generator version | 0.3.0 |

Following controlled scenario injection, the assembled dataset contains 10,414 transactions and 18,269 non-monetary account activities. These totals include 32 injected transactions and 25 injected account activities distributed across 15 scenario episodes involving 15 distinct accounts.

The derived session-level feature dataset contains 5,252 sessions, including 15 sessions associated with injected scenarios. The baseline data remain unchanged and serve as the reference for account-specific behavioral statistics.

## 9. Controlled vocabularies and conventions

### 9.1 Transaction types

The `transaction_type` field uses the following synthetic categories:

| Value        | Description          |
| ------------ | -------------------- |
| `payment`    | Payment of a bill or financial obligation  |
| `transfer`   | Transfer of funds between accounts    |
| `purchase`   | Payment associated with a purchase of goods or services |

### 9.2 Account activity types

The `activity_type` field uses the following categories:

| Value                 | Description                              |
| --------------------- | ---------------------------------------- |
| `login`               | Successful account login                 |
| `failed_login`        | Unsuccessful login attempt               |
| `balance_inquiry`     | Account balance consultation             |
| `limit_inquiry`       | Account limit consultation               |
| `beneficiary_view`    | Consultation of a registered beneficiary |
| `beneficiary_add`     | Addition of a beneficiary                |
| `statement_view`      | Consultation of an account statement     |
| `device_registration` | Registration-related account activity    |

### 9.3 Activity outcomes

The `outcome` field records the result of an account activity. The generated values are:

| Value     | Description                             |
| --------- | --------------------------------------- |
| `success` | Activity completed successfully         |
| `failed`  | Activity did not complete successfully |

In the current baseline, `failed_login` events have the outcome `failed`, while all other generated account activities have the outcome `success`.

### 9.4 Channel and network classifications

The `channel` field uses the following values:

- `web`
- `mobile`
- `branch`

The `network_type` field uses the following classifications:

- `residential`
- `mobile`
- `corporate`
- `vpn`

These values are assigned within the synthetic generation environment and do not imply real-world network characteristics.

### 9.5 Identifier conventions

The dataset uses artificial identifiers to distinguish entities and events. Identifier prefixes include:

| Prefix | Entity                       |
| ------ | ---------------------------- |
| `ACC_` | Account                      |
| `TXN_` | Financial transaction        |
| `EVT_` | Account activity event       |
| `SES_` | Session                      |
| `CP_`  | Counterparty                 |
| `DEV_` | Device                       |
| `LOC_` | Location                     |
| `ASN_` | Autonomous system identifier |

These identifiers are synthetic and have no external referential meaning.

### 9.6 Temporal and geographic conventions

Timestamps are stored in `YYYY-MM-DD HH:MM:SS` format without an explicit timezone offset.

The `latitude` and `longitude` fields contain artificial coordinates assigned through the synthetic location registry. They are intended to support controlled spatial and contextual analysis and must not be interpreted as actual geographic positions.

### 9.7 Amount conventions

The `amount` field contains synthetic monetary values represented as numeric amounts with two decimal places. No specific real-world currency is assigned to these values.

### 9.8 Session-level features

| Feature | Description |
|---|---|
| `max_transactions_10min` | Maximum number of transactions observed within any rolling 10-minute window during a session. |
| `baseline_max_transactions_10min` | Maximum number of transactions observed within any rolling 10-minute window for the account during the baseline reference period (days 1–20). |
| `transactions_10min_excess_vs_baseline` | Difference between the session's maximum rolling 10-minute transaction count and the account's baseline maximum. Positive values indicate that the session exceeded the account's historical baseline maximum. |

## 10. Limitations

The dataset is synthetic and designed for controlled methodological demonstration. It does not represent empirically observed customer behavior, actual fraud incidence, real geographic relationships or production banking infrastructure. The generated baseline does not establish detection effectiveness or validate lifecycle stage assignments.

The transaction model covers selected outgoing financial activities (`payment`, `purchase`, and `transfer`). It does not represent cash withdrawals, incoming fund movements, or the full range of banking operations. Similarly, the non-monetary activity stream is limited to selected account events, including login, failed login, balance inquiry, limit inquiry, beneficiary consultation and addition, statement viewing and device registration. It does not capture the full range of customer interactions or account-management activities that may occur in a production banking environment.