# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0

"""Transaction feature vocabularies shared by normal, fraud, and decoy data."""

NORMAL_DESCRIPTIONS: tuple[str, ...] = (
    "grocery store purchase",
    "salary deposit",
    "utility bill payment",
    "online subscription",
    "restaurant payment",
    "atm withdrawal",
    "peer to peer transfer",
    "insurance premium",
    "mortgage payment",
    "investment deposit",
)

SUSPICIOUS_DESCRIPTIONS: tuple[str, ...] = (
    "offshore transfer to tax haven",
    "structuring deposit below threshold",
    "rapid movement of funds between accounts",
    "shell company payment",
    "layered transfer via intermediary",
    "round-trip transaction",
    "dormant account sudden activity",
    "high-value cross-border wire",
)

DECOY_DESCRIPTIONS: tuple[str, ...] = (
    "supplier invoice settlement",
    "intercompany treasury sweep",
    "payroll batch funding",
    "merchant settlement payout",
    "loan disbursement",
    "dividend distribution",
    "property purchase completion",
    "fleet lease payment",
)

# Medium/high hardness deliberately uses identical support for every class.
# Labels must not be recoverable perfectly from an exact timestamp or phrase.
HARDENED_DESCRIPTIONS = NORMAL_DESCRIPTIONS + SUSPICIOUS_DESCRIPTIONS + DECOY_DESCRIPTIONS
HARDENED_TIMESTAMPS: tuple[str, ...] = (
    "2024-01-01T10:00:00",
    "2024-01-01T11:00:00",
    "2024-01-01T12:00:00",
    "2024-01-01T13:00:00",
)
