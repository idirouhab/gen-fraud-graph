# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the synthetic fraud graph generator."""

import math
from dataclasses import dataclass, field
from typing import Literal

Hardness = Literal["low", "medium", "high"]

# Difficulty presets controlling how hard the data is to separate by trivial
# heuristics.  ``low`` reproduces the original behaviour exactly (a single
# sentinel fraud amount, disjoint rings, no decoy cycles), so defaults are
# backward compatible.
_HARDNESS_PRESETS: dict[str, dict[str, float]] = {
    # amount_jitter:   relative +/- jitter applied to the fraud sentinel amount
    #                  (0.0 means every fraud edge keeps the exact sentinel).
    # ring_overlap:    probability that a new ring reuses (shares) an account
    #                  from an existing ring, creating overlapping rings.
    # decoy_ratio:     number of decoy legitimate high-value cycles to inject,
    #                  expressed as a fraction of the fraud-ring count.
    "low": {"amount_jitter": 0.0, "ring_overlap": 0.0, "decoy_ratio": 0.0},
    "medium": {"amount_jitter": 0.25, "ring_overlap": 0.25, "decoy_ratio": 0.5},
    "high": {"amount_jitter": 0.5, "ring_overlap": 0.5, "decoy_ratio": 1.0},
}


@dataclass
class Config:
    """Generator configuration.

    Args:
        scale_factor: Multiplier over the base sizes.  ``1.0`` produces ~10 M
            accounts and ~90 M transactions.  Use ``0.01`` for ~100 K accounts.
        num_fraud_rings: Number of cyclic fraud patterns to inject.  When
            *None* it is derived automatically from *scale_factor*.
        fraud_ring_depth_range: Min/max depth (hops) of each fraud ring.
        embedding_provider: ``"fake"`` (random vectors, no deps), ``"local"``
            (SentenceTransformers), or ``"openai"`` (requires API key).
        embedding_dim: Dimensionality of generated embeddings.
        workers: Parallel processes for account/transaction generation.
        batches_per_worker: File chunks each worker produces.
        output_format: ``"csv"`` (generic) or ``"neptune"`` (AWS Neptune
            bulk-load headers).
        compress: Whether to ZIP the output CSV files.
        output_dir: Destination directory for generated files.
        hardness: Difficulty preset (``"low"``, ``"medium"`` or ``"high"``)
            controlling how hard the fraud data is to separate by trivial
            heuristics.  ``"low"`` (the default) is backward compatible: fraud
            edges keep a single sentinel amount, rings are disjoint, and no
            decoy cycles are injected.  Higher levels jitter fraud amounts,
            overlap rings, and inject legitimate high-value (decoy) cycles so
            that pure amount-thresholding and pure cycle-topology each fail.
    """

    scale_factor: float = 1.0
    num_fraud_rings: int | None = None
    fraud_ring_depth_range: tuple[int, int] = (4, 7)
    embedding_provider: Literal["fake", "local", "openai"] = "fake"
    embedding_dim: int = 768
    workers: int = 1
    batches_per_worker: int = 1
    output_format: Literal["csv", "neptune"] = "csv"
    compress: bool = False
    output_dir: str = "data"
    hardness: Hardness = "low"

    # Derived — computed in __post_init__
    num_accounts: int = field(init=False)
    num_transactions: int = field(init=False)
    amount_jitter: float = field(init=False)
    ring_overlap: float = field(init=False)
    decoy_ratio: float = field(init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.scale_factor, (int, float))
            or isinstance(self.scale_factor, bool)
            or not math.isfinite(self.scale_factor)
            or self.scale_factor <= 0
        ):
            raise ValueError("scale_factor must be finite and greater than zero")
        if not isinstance(self.workers, int) or isinstance(self.workers, bool) or self.workers <= 0:
            raise ValueError("workers must be a positive integer")
        if (
            not isinstance(self.batches_per_worker, int)
            or isinstance(self.batches_per_worker, bool)
            or self.batches_per_worker <= 0
        ):
            raise ValueError("batches_per_worker must be a positive integer")
        if (
            not isinstance(self.embedding_dim, int)
            or isinstance(self.embedding_dim, bool)
            or self.embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer")
        if self.embedding_provider not in {"fake", "local", "openai"}:
            raise ValueError(
                "embedding_provider must be one of ['fake', 'local', 'openai'], "
                f"got {self.embedding_provider!r}"
            )
        if self.output_format not in {"csv", "neptune"}:
            raise ValueError(
                f"output_format must be one of ['csv', 'neptune'], got {self.output_format!r}"
            )
        if (
            not isinstance(self.fraud_ring_depth_range, tuple)
            or len(self.fraud_ring_depth_range) != 2
            or any(
                not isinstance(depth, int) or isinstance(depth, bool)
                for depth in self.fraud_ring_depth_range
            )
        ):
            raise ValueError("fraud_ring_depth_range must contain exactly two integer depths")
        min_depth, max_depth = self.fraud_ring_depth_range
        if min_depth < 2:
            raise ValueError("minimum fraud ring depth must be at least 2")
        if max_depth < min_depth:
            raise ValueError("maximum fraud ring depth must be at least the minimum depth")
        if self.num_fraud_rings is not None and (
            not isinstance(self.num_fraud_rings, int)
            or isinstance(self.num_fraud_rings, bool)
            or self.num_fraud_rings < 0
        ):
            raise ValueError("num_fraud_rings must be a non-negative integer or None")

        self.num_accounts = int(10_000_000 * self.scale_factor)
        self.num_transactions = int(90_000_000 * self.scale_factor)
        if self.num_fraud_rings is None:
            self.num_fraud_rings = max(10, int(1000 * self.scale_factor))

        if self.hardness not in _HARDNESS_PRESETS:
            raise ValueError(
                f"hardness must be one of {sorted(_HARDNESS_PRESETS)}, got {self.hardness!r}"
            )
        preset = _HARDNESS_PRESETS[self.hardness]
        self.amount_jitter = preset["amount_jitter"]
        self.ring_overlap = preset["ring_overlap"]
        self.decoy_ratio = preset["decoy_ratio"]

        if self.num_transactions > 0 and self.num_accounts < 2:
            raise ValueError(
                f"configuration generates {self.num_transactions} transactions but only "
                f"{self.num_accounts} account; positive transaction counts require at "
                "least 2 accounts"
            )

        # FraudRingGenerator samples each ring depth independently and allocates
        # every ring from a distinct account pool before optional overlap. Check
        # the maximum possible demand so an accepted configuration works for
        # every random draw rather than failing nondeterministically at runtime.
        required_fraud_accounts = self.num_fraud_rings * max_depth
        if required_fraud_accounts > self.num_accounts:
            raise ValueError(
                f"configuration can require up to {required_fraud_accounts} distinct "
                f"fraud-ring accounts but only {self.num_accounts} are generated; "
                "increase scale_factor or reduce num_fraud_rings/depth"
            )
