# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0

"""Core generator — orchestrates account, transaction, and fraud generation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm

from gen_fraud_graph.config import Config
from gen_fraud_graph.embeddings import EmbeddingGenerator
from gen_fraud_graph.exporters import get_headers
from gen_fraud_graph.typologies import FraudRingGenerator

# ---------------------------------------------------------------------------
# Normal transaction descriptions
# ---------------------------------------------------------------------------

NORMAL_DESCRIPTIONS: list[str] = [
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
]

_MANIFEST_FILENAME = "generation_manifest.json"


# ---------------------------------------------------------------------------
# Workload planning helpers
# ---------------------------------------------------------------------------


def _split_workload(total: int, num_shards: int) -> list[tuple[int, int]]:
    """Split ``total`` rows across ``num_shards`` shards without dropping rows."""
    if num_shards <= 0:
        raise ValueError("num_shards must be greater than zero")

    base, remainder = divmod(total, num_shards)
    shards: list[tuple[int, int]] = []
    start = 0

    for shard_idx in range(num_shards):
        count = base + (1 if shard_idx < remainder else 0)
        shards.append((start, count))
        start += count

    return shards


def _stable_seed(base_seed: int, namespace: str, record_id: int) -> int:
    """Derive a stable per-record seed without relying on process RNG state."""
    value = f"{base_seed}:{namespace}:{record_id}".encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "big")


def _existing_row_count(csv_path: str, expected_headers: list[str], count: int) -> int:
    """Validate a resumable shard and return its existing data-row count."""
    with open(csv_path, newline="") as fh:
        reader = csv.reader(fh)
        try:
            actual_headers = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Cannot resume empty shard: {csv_path}") from exc
        if actual_headers != expected_headers:
            raise ValueError(
                f"Cannot resume {csv_path}: header does not match the requested output format"
            )
        existing_rows = sum(1 for _ in reader)
    if existing_rows > count:
        raise ValueError(
            f"Cannot resume {csv_path}: it contains {existing_rows} rows, expected at most {count}"
        )
    return existing_rows


def _manifest_payload(config: Config) -> dict[str, object]:
    """Return the generation settings that must match for a safe resume."""
    return {
        "schema_version": 1,
        "seed": config.seed,
        "num_accounts": config.num_accounts,
        "num_transactions": config.num_transactions,
        "num_fraud_rings": config.num_fraud_rings,
        "fraud_ring_depth_range": list(config.fraud_ring_depth_range),
        "embedding_provider": config.embedding_provider,
        "embedding_dim": config.embedding_dim,
        "workers": config.workers,
        "batches_per_worker": config.batches_per_worker,
        "output_format": config.output_format,
        "compress": config.compress,
        "hardness": config.hardness,
        "amount_jitter": config.amount_jitter,
        "ring_overlap": config.ring_overlap,
        "decoy_ratio": config.decoy_ratio,
    }


def _prepare_output_directory(config: Config) -> None:
    """Create or validate the run manifest before any generated file is changed."""
    os.makedirs(config.output_dir, exist_ok=True)
    manifest_path = os.path.join(config.output_dir, _MANIFEST_FILENAME)
    expected = _manifest_payload(config)

    if os.path.exists(manifest_path):
        try:
            with open(manifest_path) as fh:
                actual = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot resume: invalid manifest at {manifest_path}") from exc
        if actual != expected:
            changed = sorted(
                key for key in set(actual) | set(expected) if actual.get(key) != expected.get(key)
            )
            raise ValueError(
                "Cannot resume with different generation settings "
                f"({', '.join(changed)}). Use a new output directory."
            )
        return

    generated_dirs = ("accounts", "transactions", "fraud")
    if any(
        os.path.isdir(os.path.join(config.output_dir, name))
        and any(os.scandir(os.path.join(config.output_dir, name)))
        for name in generated_dirs
    ):
        raise ValueError(
            f"Cannot safely resume {config.output_dir}: generated files exist without "
            f"{_MANIFEST_FILENAME}. Use a new output directory."
        )

    temporary_path = f"{manifest_path}.tmp"
    with open(temporary_path, "w") as fh:
        json.dump(expected, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(temporary_path, manifest_path)


# ---------------------------------------------------------------------------
# Worker functions (must be top-level for multiprocessing)
# ---------------------------------------------------------------------------


def _generate_accounts_chunk(
    worker_id: int,
    batch_id: int,
    start_id: int,
    count: int,
    provider: str,
    dim: int,
    output_dir: str,
    fmt: str = "csv",
    seed: int = 42,
) -> str:
    """Generate a chunk of account rows (called by ProcessPoolExecutor)."""
    embedder = EmbeddingGenerator(provider, dim=dim)  # type: ignore[arg-type]

    acc_dir = os.path.join(output_dir, "accounts")
    os.makedirs(acc_dir, exist_ok=True)

    headers = get_headers("account", fmt)  # type: ignore[arg-type]
    csv_path = os.path.join(acc_dir, f"accounts_{worker_id}_{batch_id}.csv")

    # Resume support
    existing_rows = 0
    file_exists = os.path.exists(csv_path)
    if file_exists:
        existing_rows = _existing_row_count(csv_path, headers, count)
        if existing_rows >= count:
            return f"Worker {worker_id} Batch {batch_id}: Skipped (already complete)"
        print(f"  Worker {worker_id} Batch {batch_id}: Resuming from row {existing_rows}")

    batch_size = 5_000
    with open(csv_path, "a", newline="") as fh:
        writer = csv.writer(fh)
        if not file_exists:
            writer.writerow(headers)

        for i in range(max(0, existing_rows), count, batch_size):
            chunk_count = min(batch_size, count - i)
            batch_texts: list[str] = []
            batch_rows: list[list] = []
            embedding_seeds: list[int] = []

            for j in range(chunk_count):
                uid = start_id + i + j
                rng = random.Random(_stable_seed(seed, "account", uid))
                aid = f"acc_{uid}"
                name = f"Customer_{uid}"
                batch_texts.append(name)
                embedding_seeds.append(_stable_seed(seed, "account_embedding", uid))

                row: list = [
                    aid,
                    name,
                    round(rng.uniform(100, 100_000), 2),
                    round(rng.uniform(0, 1), 4),
                    "2023-01-01",
                ]
                if fmt == "neptune":
                    row.insert(1, "Account")
                batch_rows.append(row)

            if fmt == "neptune":
                embeddings = embedder.generate(batch_texts, seeds=embedding_seeds)
                final_rows = []
                for idx, r in enumerate(batch_rows):
                    vec = embeddings[idx]
                    if isinstance(vec, np.ndarray):
                        vec = vec.tolist()
                    final_rows.append(r + [";".join(map(str, vec))])
            else:
                final_rows = batch_rows

            writer.writerows(final_rows)
            if (i + chunk_count) % 50_000 == 0:
                print(f"  Worker {worker_id} Batch {batch_id}: {i + chunk_count} accounts written")

    return f"Worker {worker_id} Batch {batch_id}: Generated {count} accounts"


def _generate_transactions_chunk(
    worker_id: int,
    batch_id: int,
    start_tx_id: int,
    count: int,
    total_accounts: int,
    provider: str,
    dim: int,
    output_dir: str,
    fmt: str = "csv",
    seed: int = 42,
) -> str:
    """Generate a chunk of transaction rows (called by ProcessPoolExecutor)."""
    embedder = EmbeddingGenerator(provider, dim=dim)  # type: ignore[arg-type]

    tx_dir = os.path.join(output_dir, "transactions")
    os.makedirs(tx_dir, exist_ok=True)

    headers = get_headers("transaction", fmt)  # type: ignore[arg-type]
    csv_path = os.path.join(tx_dir, f"transactions_{worker_id}_{batch_id}.csv")

    # Resume support
    existing_rows = 0
    file_exists = os.path.exists(csv_path)
    if file_exists:
        existing_rows = _existing_row_count(csv_path, headers, count)
        if existing_rows >= count:
            return f"Worker {worker_id} Batch {batch_id}: Skipped (already complete)"
        print(f"  Worker {worker_id} Batch {batch_id}: Resuming from row {existing_rows}")

    embed_batch_size = 5_000
    with open(csv_path, "a", newline="") as fh:
        writer = csv.writer(fh)
        if not file_exists:
            writer.writerow(headers)

        for i in range(max(0, existing_rows), count, embed_batch_size):
            chunk_count = min(embed_batch_size, count - i)
            batch_texts: list[str] = []
            batch_rows: list[list] = []
            embedding_seeds: list[int] = []

            for j in range(chunk_count):
                tx_uid = start_tx_id + i + j
                rng = random.Random(_stable_seed(seed, "transaction", tx_uid))
                src_idx = rng.randrange(total_accounts)
                dst_idx = rng.randrange(total_accounts - 1)
                if dst_idx >= src_idx:
                    dst_idx += 1
                src = f"acc_{src_idx}"
                dst = f"acc_{dst_idx}"

                desc = rng.choice(NORMAL_DESCRIPTIONS)
                batch_texts.append(desc)
                embedding_seeds.append(_stable_seed(seed, "transaction_embedding", tx_uid))

                row: list = [
                    f"tx_{tx_uid}",
                    src,
                    dst,
                    round(rng.uniform(10, 500), 2),
                    "2024-01-01T10:00:00",
                    desc,
                ]
                if fmt == "neptune":
                    row.insert(3, "TRANSFER")
                batch_rows.append(row)

            embeddings = embedder.generate(batch_texts, seeds=embedding_seeds)

            final_rows: list[list] = []
            for idx, r in enumerate(batch_rows):
                if fmt == "neptune":
                    final_rows.append(r)
                else:
                    vec = embeddings[idx]
                    if isinstance(vec, np.ndarray):
                        vec = vec.tolist()
                    final_rows.append(r + ["|".join(map(str, vec))])

            writer.writerows(final_rows)
            if (i + chunk_count) % 50_000 == 0:
                print(
                    f"  Worker {worker_id} Batch {batch_id}: "
                    f"{i + chunk_count} transactions written"
                )

    return f"Worker {worker_id} Batch {batch_id}: Generated {count} transactions"


# ---------------------------------------------------------------------------
# High-level orchestrator
# ---------------------------------------------------------------------------


class FraudGraphGenerator:
    """Orchestrates the full synthetic fraud-graph generation pipeline.

    Usage::

        from gen_fraud_graph import FraudGraphGenerator, Config

        cfg = Config(scale_factor=0.01, embedding_provider="fake")
        gen = FraudGraphGenerator(cfg)
        gen.run()

    The output directory will contain:

    * ``accounts/``  — account node CSVs (one per worker × batch)
    * ``transactions/`` — legitimate transaction edge CSVs
    * ``fraud/`` — ``transactions_fraud.csv`` and ``fraud_cases.csv``
    """

    def __init__(self, config: Config) -> None:
        self.cfg = config

    def run(self, *, skip_accounts: bool = False) -> None:
        """Execute the three-phase generation pipeline.

        Args:
            skip_accounts: If *True*, skip Phase 1 (useful when resuming).
        """
        cfg = self.cfg
        _prepare_output_directory(cfg)

        print("=" * 50)
        print("gen_fraud_graph — Synthetic Fraud Graph Generator")
        print("=" * 50)
        print(f"  Scale factor : {cfg.scale_factor}")
        print(f"  Accounts     : {cfg.num_accounts:,}")
        print(f"  Transactions : {cfg.num_transactions:,}")
        print(f"  Fraud rings  : {cfg.num_fraud_rings:,}")
        print(f"  Hardness     : {cfg.hardness}")
        print(f"  Format       : {cfg.output_format}")
        print(f"  Embedding    : {cfg.embedding_provider}")
        print(f"  Seed         : {cfg.seed}")
        print(f"  Workers      : {cfg.workers}")
        print(f"  Compress     : {cfg.compress}")
        print(f"  Output       : {cfg.output_dir}")
        print("=" * 50)

        # Phase 1 — Accounts
        if not skip_accounts:
            self._generate_accounts()
        else:
            print("\n[Phase 1] Skipping accounts (--skip-accounts)")

        # Phase 2 — Transactions
        self._generate_transactions()

        # Phase 3 — Fraud rings
        self._generate_fraud()

        print("\nDone! All data generated.")

    # ------------------------------------------------------------------

    def _generate_accounts(self) -> None:
        cfg = self.cfg
        print("\n[Phase 1] Generating accounts...")

        shard_plan = _split_workload(cfg.num_accounts, cfg.workers * cfg.batches_per_worker)

        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            futures = []
            for w in range(cfg.workers):
                for b in range(cfg.batches_per_worker):
                    global_idx = w * cfg.batches_per_worker + b
                    start_id, count = shard_plan[global_idx]
                    futures.append(
                        pool.submit(
                            _generate_accounts_chunk,
                            w,
                            b,
                            start_id,
                            count,
                            cfg.embedding_provider,
                            cfg.embedding_dim,
                            cfg.output_dir,
                            cfg.output_format,
                            cfg.seed,
                        )
                    )
            for f in tqdm(futures, total=len(futures), desc="Account batches"):
                f.result()

    def _generate_transactions(self) -> None:
        cfg = self.cfg
        print("\n[Phase 2] Generating transactions...")

        shard_plan = _split_workload(cfg.num_transactions, cfg.workers * cfg.batches_per_worker)

        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            futures = []
            for w in range(cfg.workers):
                for b in range(cfg.batches_per_worker):
                    global_idx = w * cfg.batches_per_worker + b
                    start_id, count = shard_plan[global_idx]
                    futures.append(
                        pool.submit(
                            _generate_transactions_chunk,
                            w,
                            b,
                            start_id,
                            count,
                            cfg.num_accounts,
                            cfg.embedding_provider,
                            cfg.embedding_dim,
                            cfg.output_dir,
                            cfg.output_format,
                            cfg.seed,
                        )
                    )
            for f in tqdm(futures, total=len(futures), desc="Transaction batches"):
                f.result()

    def _generate_fraud(self) -> None:
        cfg = self.cfg
        print("\n[Phase 3] Generating fraud rings...")

        embedder = EmbeddingGenerator(cfg.embedding_provider, dim=cfg.embedding_dim)
        # cfg.num_fraud_rings is resolved to int in Config.__post_init__
        assert cfg.num_fraud_rings is not None
        fraud_gen = FraudRingGenerator(
            num_rings=cfg.num_fraud_rings,
            depth_range=cfg.fraud_ring_depth_range,
            amount_jitter=cfg.amount_jitter,
            ring_overlap=cfg.ring_overlap,
            decoy_ratio=cfg.decoy_ratio,
            seed=cfg.seed,
        )
        n_tx, _ = fraud_gen.generate(
            max_account_id=cfg.num_accounts,
            start_tx_id=cfg.num_transactions,
            embedder=embedder,
            output_dir=cfg.output_dir,
            fmt=cfg.output_format,
            compress=cfg.compress,
        )
        print(f"  Injected {n_tx:,} fraud transactions across {cfg.num_fraud_rings:,} rings")
