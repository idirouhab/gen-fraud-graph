# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0

"""Shared loading and validation for generated fraud-case ground truth."""

from __future__ import annotations

import csv
from dataclasses import dataclass


@dataclass(frozen=True)
class FraudCase:
    """A validated, ordered fraud cycle from ``fraud_cases.csv``."""

    pattern_id: str
    start_acc_id: str
    pattern_type: str
    accounts: tuple[str, ...]

    @property
    def depth(self) -> int:
        """Return the number of accounts/edges in the cycle."""
        return len(self.accounts)


def _parse_case(row: dict[str, str | None], row_number: int) -> FraudCase:
    """Validate and normalize one fraud-case CSV row."""
    prefix = f"Invalid fraud case at row {row_number}"
    pattern_id = (row.get("pattern_id") or "").strip()
    start_acc_id = (row.get("start_acc_id") or "").strip()
    pattern_type = (row.get("pattern_type") or "").strip()
    involved = (row.get("involved_accounts") or "").strip()

    if not pattern_id:
        raise ValueError(f"{prefix}: pattern_id is required")
    if pattern_type != "cycle":
        raise ValueError(f"{prefix}: pattern_type must be 'cycle'")
    try:
        depth = int((row.get("depth") or "").strip())
    except ValueError as exc:
        raise ValueError(f"{prefix}: depth must be an integer") from exc

    accounts = tuple(part.strip() for part in involved.split("|"))
    if not involved or any(not account for account in accounts):
        raise ValueError(f"{prefix}: involved_accounts must contain non-empty ids")
    if depth != len(accounts):
        raise ValueError(
            f"{prefix}: depth {depth} does not match {len(accounts)} involved accounts"
        )
    if depth < 2:
        raise ValueError(f"{prefix}: a cycle requires at least two accounts")
    if len(set(accounts)) != len(accounts):
        raise ValueError(f"{prefix}: involved_accounts must be unique within a cycle")
    if not start_acc_id or start_acc_id != accounts[0]:
        raise ValueError(f"{prefix}: start_acc_id must match the first involved account")

    return FraudCase(pattern_id, start_acc_id, pattern_type, accounts)


def load_fraud_cases(fraud_cases_path: str) -> list[FraudCase]:
    """Load and validate every row in a ``fraud_cases.csv`` file."""
    with open(fraud_cases_path, newline="") as fh:
        reader = csv.DictReader(fh)
        required = {
            "pattern_id",
            "start_acc_id",
            "pattern_type",
            "depth",
            "involved_accounts",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Invalid fraud case header: missing {', '.join(sorted(missing))}")
        return [_parse_case(row, row_number) for row_number, row in enumerate(reader, start=2)]
